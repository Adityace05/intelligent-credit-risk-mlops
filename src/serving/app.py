"""
Credit Risk Prediction API
--------------------------
Production-oriented FastAPI application for credit default prediction.

Features:
- Startup model and metadata validation
- Configurable model and metadata paths
- Pydantic request validation
- Centralized feature preparation
- Structured logging
- Health and readiness endpoints
- Safe exception handling
- Configurable decision threshold

Run:
    uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""

import os
import json
import logging

from pathlib import Path
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict, field_validator

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = Path(
    os.getenv("MODEL_PATH", str(PROJECT_ROOT / "models" / "xgboost_model.pkl"))
)

METADATA_PATH = Path(
    os.getenv(
        "FEATURE_METADATA_PATH", str(PROJECT_ROOT / "models" / "feature_metadata.json")
    )
)

MODEL_THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.25"))

API_VERSION = "1.1.0"


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format=("%(asctime)s | " "%(levelname)s | " "%(name)s | " "%(message)s"),
)

logger = logging.getLogger("credit-risk-api")


# ============================================================
# 3. GLOBAL MODEL STATE
# ============================================================

model = None
model_info = None

feature_columns = None
feature_defaults = None

model_ready = False


# ============================================================
# 4. MODEL LOADING
# ============================================================


def load_model_artifacts():
    """
    Load the trained model and feature metadata.

    Raises:
        FileNotFoundError:
            If model or metadata is missing.

        ValueError:
            If metadata is invalid.
    """

    global model
    global model_info
    global feature_columns
    global feature_defaults
    global model_ready

    logger.info("Starting model initialization...")

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    loaded_model = joblib.load(MODEL_PATH)

    if not hasattr(loaded_model, "predict_proba"):

        raise ValueError("Loaded model does not support predict_proba().")

    # --------------------------------------------------------
    # Load metadata
    # --------------------------------------------------------

    if not METADATA_PATH.is_file():

        raise FileNotFoundError(f"Feature metadata not found: {METADATA_PATH}")

    with METADATA_PATH.open("r", encoding="utf-8") as file:

        metadata = json.load(file)

    columns = metadata.get("feature_columns")
    defaults = metadata.get("feature_defaults")

    if not isinstance(columns, list) or not columns:

        raise ValueError("Invalid feature_columns in metadata.")

    if not isinstance(defaults, dict):

        raise ValueError("Invalid feature_defaults in metadata.")

    if len(columns) != len(set(columns)):

        raise ValueError("Duplicate feature names found in metadata.")

    missing_defaults = set(columns) - set(defaults)

    if missing_defaults:

        raise ValueError(f"Missing feature defaults: {sorted(missing_defaults)}")

    if not all(np.isfinite(float(defaults[col])) for col in columns):

        raise ValueError("Feature metadata contains non-finite default values.")

    # --------------------------------------------------------
    # Validate model feature count
    # --------------------------------------------------------

    if hasattr(loaded_model, "n_features_in_"):

        expected_features = loaded_model.n_features_in_

        if expected_features != len(columns):

            raise ValueError(
                f"Model expects {expected_features} features, "
                f"but metadata contains {len(columns)}."
            )

    # --------------------------------------------------------
    # Identify positive class
    # --------------------------------------------------------

    if hasattr(loaded_model, "classes_"):

        classes = list(loaded_model.classes_)

        if 1 not in classes:

            raise ValueError(f"Positive class 1 not found. Model classes: {classes}")

    # --------------------------------------------------------
    # Assign global state only after validation
    # --------------------------------------------------------

    model = loaded_model

    feature_columns = columns

    feature_defaults = {col: float(defaults[col]) for col in columns}

    model_info = {
        "model_name": metadata.get("model_name", "XGBoost"),
        "model_version": metadata.get("model_version", "1.0.0"),
        "roc_auc": metadata.get("model_roc_auc"),
        "ks_statistic": metadata.get("model_ks"),
        "n_features": len(columns),
        "model_file": MODEL_PATH.name,
    }

    model_ready = True

    logger.info(
        "Model loaded successfully | " "Model=%s | Features=%d",
        model_info["model_name"],
        len(columns),
    )


# ============================================================
# 5. APPLICATION LIFECYCLE
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load model artifacts during application startup.

    The application fails to start if required artifacts
    are missing or invalid.
    """

    try:

        load_model_artifacts()

        logger.info("Credit Risk API startup successful.")

    except Exception:

        logger.exception("Application startup failed during model initialization.")

        raise

    yield

    logger.info("Credit Risk API shutting down.")

    global model_ready
    model_ready = False


# ============================================================
# 6. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Credit Risk Prediction API",
    description=(
        "Machine learning API for estimating " "loan default probability using XGBoost."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# ============================================================
# 7. REQUEST SCHEMA
# ============================================================


class ApplicantData(BaseModel):
    """
    Simplified applicant information.

    Historical bureau, previous-loan and repayment features
    are not collected through this request.

    Those unavailable features currently use training-data
    median defaults.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    # Demographics

    age_years: float = Field(..., ge=18, le=100, description="Applicant age in years.")

    gender: str = Field(..., description="Applicant gender: M or F.")

    # Financial information

    amt_income_total: float = Field(..., gt=0, description="Annual income.")

    amt_credit: float = Field(..., gt=0, description="Requested credit amount.")

    amt_annuity: float = Field(..., gt=0, description="Annual loan annuity.")

    amt_goods_price: float = Field(..., gt=0, description="Price of goods.")

    # External credit scores

    ext_source_1: float = Field(
        0.5,
        ge=0,
        le=1,
    )

    ext_source_2: float = Field(
        0.5,
        ge=0,
        le=1,
    )

    ext_source_3: float = Field(
        0.5,
        ge=0,
        le=1,
    )

    # Employment

    employed_years: float = Field(
        0,
        ge=0,
        le=60,
    )

    # Family

    cnt_fam_members: float = Field(
        1,
        ge=1,
        le=20,
    )

    cnt_children: float = Field(
        0,
        ge=0,
        le=20,
    )

    @field_validator("gender")
    @classmethod
    def validate_gender(cls, value):

        value = value.upper()

        if value not in {"M", "F"}:

            raise ValueError("Gender must be either M or F.")

        return value

    @field_validator(
        "age_years",
        "amt_income_total",
        "amt_credit",
        "amt_annuity",
        "amt_goods_price",
        "ext_source_1",
        "ext_source_2",
        "ext_source_3",
        "employed_years",
        "cnt_fam_members",
        "cnt_children",
    )
    @classmethod
    def validate_finite_values(cls, value):

        if not np.isfinite(value):

            raise ValueError("Input must be a finite number.")

        return value


# ============================================================
# 8. RESPONSE SCHEMA
# ============================================================


class PredictionResponse(BaseModel):

    model_config = ConfigDict(protected_namespaces=())

    probability_default: float

    probability_repaid: float

    decision: str

    risk_band: str

    model_version: str

    timestamp: str

    notice: str


# ============================================================
# 9. FEATURE ENGINEERING FOR API
# ============================================================


def prepare_features(data: ApplicantData) -> pd.DataFrame:
    """
    Convert applicant information into the model's
    expected feature representation.

    Unavailable historical features use training medians.

    Derived features are recalculated using the supplied
    applicant information.
    """

    if feature_columns is None or feature_defaults is None:

        raise RuntimeError("Feature metadata has not been initialized.")

    # --------------------------------------------------------
    # Start with training median values
    # --------------------------------------------------------

    features = pd.DataFrame(
        [feature_defaults],
        columns=feature_columns,
    )

    # --------------------------------------------------------
    # Direct feature mapping
    # --------------------------------------------------------

    direct_features = {
        "AMT_INCOME_TOTAL": data.amt_income_total,
        "AMT_CREDIT": data.amt_credit,
        "AMT_ANNUITY": data.amt_annuity,
        "AMT_GOODS_PRICE": data.amt_goods_price,
        "CNT_FAM_MEMBERS": data.cnt_fam_members,
        "CNT_CHILDREN": data.cnt_children,
        "EXT_SOURCE_1": data.ext_source_1,
        "EXT_SOURCE_2": data.ext_source_2,
        "EXT_SOURCE_3": data.ext_source_3,
        "AGE_YEARS": data.age_years,
        "EMPLOYED_YEARS": data.employed_years,
        # Original Home Credit day-based features
        "DAYS_BIRTH": -data.age_years * 365.25,
        "DAYS_EMPLOYED": -data.employed_years * 365.25,
    }

    for column, value in direct_features.items():

        if column in features.columns:

            features.loc[0, column] = value

    # --------------------------------------------------------
    # Derived financial features
    # --------------------------------------------------------

    income = data.amt_income_total

    credit = data.amt_credit

    annuity = data.amt_annuity

    goods = data.amt_goods_price

    family = data.cnt_fam_members

    children = data.cnt_children

    derived_features = {
        "CREDIT_INCOME_RATIO": credit / income,
        "ANNUITY_INCOME_RATIO": annuity / income,
        "CREDIT_TERM": credit / annuity,
        "CREDIT_GOODS_RATIO": credit / goods,
        "INCOME_PER_PERSON": income / (family + 1),
        "INCOME_PER_CHILD": income / (children + 1),
        "ANNUITY_CREDIT_RATIO": annuity / credit,
        "DOWN_PAYMENT_RATIO": (goods - credit) / goods,
        "INCOME_PER_FAMILY_MEMBER": income / (family + 1),
        "EMPLOYMENT_RATIO": data.employed_years / (data.age_years + 1),
        "START_WORK_AGE": data.age_years - data.employed_years,
        "RETIREMENT_AGE_REMAINING": 65 - data.age_years,
        "EMPLOYMENT_STABILITY": data.employed_years / (data.age_years - 18 + 1),
    }

    # --------------------------------------------------------
    # External score features
    # --------------------------------------------------------

    scores = np.array(
        [
            data.ext_source_1,
            data.ext_source_2,
            data.ext_source_3,
        ],
        dtype=np.float64,
    )

    derived_features.update(
        {
            "EXT_SOURCE_MEAN": float(np.mean(scores)),
            "EXT_SOURCE_STD": float(np.std(scores, ddof=1)),
            "EXT_SOURCE_MIN": float(np.min(scores)),
            "EXT_SOURCE_MAX": float(np.max(scores)),
            "EXT_SOURCE_MEDIAN": float(np.median(scores)),
            "EXT_SOURCE_PROD": float(np.prod(scores)),
            "EXT_SOURCE_SUM": float(np.sum(scores)),
            "EXT_SOURCE_WEIGHTED": float(
                scores[0] * 0.2 + scores[1] * 0.4 + scores[2] * 0.4
            ),
            "EXT_SOURCE_1_SQUARED": data.ext_source_1**2,
            "EXT_SOURCE_2_SQUARED": data.ext_source_2**2,
            "EXT_SOURCE_3_SQUARED": data.ext_source_3**2,
            "EXT_1_2": data.ext_source_1 * data.ext_source_2,
            "EXT_1_3": data.ext_source_1 * data.ext_source_3,
            "EXT_2_3": data.ext_source_2 * data.ext_source_3,
        }
    )

    # --------------------------------------------------------
    # Apply derived features
    # --------------------------------------------------------

    for column, value in derived_features.items():

        if column in features.columns:

            features.loc[0, column] = value

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    features = features[feature_columns]

    features = features.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if features.isnull().any().any():

        raise ValueError("Prepared features contain missing values.")

    if not np.isfinite(features.to_numpy(dtype=np.float64)).all():

        raise ValueError("Prepared features contain invalid numeric values.")

    return features


# ============================================================
# 10. PREDICTION FUNCTION
# ============================================================


def predict_default_probability(features: pd.DataFrame) -> float:
    """
    Generate default probability for an applicant.

    Returns:
        Probability of default for positive class 1.
    """

    if model is None:

        raise RuntimeError("Model is not initialized.")

    probabilities = model.predict_proba(features)

    classes = list(model.classes_)

    positive_index = classes.index(1)

    probability = float(probabilities[0][positive_index])

    if not np.isfinite(probability):

        raise ValueError("Model returned an invalid probability.")

    if not 0 <= probability <= 1:

        raise ValueError("Model probability is outside [0, 1].")

    return probability


# ============================================================
# 11. RISK CLASSIFICATION
# ============================================================


def classify_risk(probability: float) -> str:
    """
    Assign risk band based on predicted default probability.
    """

    if probability < 0.10:

        return "LOW"

    elif probability < 0.25:

        return "MEDIUM"

    elif probability < 0.50:

        return "HIGH"

    return "VERY_HIGH"


# ============================================================
# 12. ROOT ENDPOINT
# ============================================================


@app.get("/")
def root():

    return {
        "service": "Credit Risk Prediction API",
        "status": "running",
        "version": API_VERSION,
        "model": (model_info["model_name"] if model_info else None),
        "documentation": "/docs",
        "health": "/health",
        "readiness": "/ready",
    }


# ============================================================
# 13. HEALTH ENDPOINT
# ============================================================


@app.get("/health")
def health():
    """
    Liveness endpoint.

    Indicates whether the API process is running.
    """

    return {
        "status": "healthy",
        "service": "credit-risk-api",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# 14. READINESS ENDPOINT
# ============================================================


@app.get("/ready")
def readiness():
    """
    Readiness endpoint.

    Indicates whether the model and metadata are loaded.
    """

    if not model_ready:

        raise HTTPException(status_code=503, detail="Model is not ready.")

    return {
        "status": "ready",
        "model_loaded": model is not None,
        "model_name": model_info["model_name"],
        "n_features": len(feature_columns),
    }


# ============================================================
# 15. MODEL INFORMATION ENDPOINT
# ============================================================


@app.get("/model/info")
def get_model_info():

    if not model_ready or model_info is None:

        raise HTTPException(status_code=503, detail="Model information is unavailable.")

    return {
        **model_info,
        "decision_threshold": MODEL_THRESHOLD,
        "api_version": API_VERSION,
    }


# ============================================================
# 16. PREDICTION ENDPOINT
# ============================================================


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(data: ApplicantData):
    """
    Predict the probability of loan default.

    Input:
        ApplicantData

    Output:
        Default probability
        Repayment probability
        Risk band
        Decision signal
    """

    if not model_ready:

        raise HTTPException(status_code=503, detail="Prediction service is not ready.")

    try:

        # ----------------------------------------------------
        # Prepare model features
        # ----------------------------------------------------

        features = prepare_features(data)

        # ----------------------------------------------------
        # Predict probability
        # ----------------------------------------------------

        probability_default = predict_default_probability(features)

        probability_repaid = 1.0 - probability_default

        # ----------------------------------------------------
        # Risk classification
        # ----------------------------------------------------

        risk_band = classify_risk(probability_default)

        # ----------------------------------------------------
        # Decision signal
        # ----------------------------------------------------

        decision = "APPROVE" if probability_default < MODEL_THRESHOLD else "REJECT"

        # ----------------------------------------------------
        # Logging
        # ----------------------------------------------------

        logger.info(
            "Prediction generated | " "Default Probability=%.4f | " "Risk=%s",
            probability_default,
            risk_band,
        )

        # ----------------------------------------------------
        # Response
        # ----------------------------------------------------

        return PredictionResponse(
            probability_default=round(probability_default, 4),
            probability_repaid=round(probability_repaid, 4),
            decision=decision,
            risk_band=risk_band,
            model_version=model_info["model_version"],
            timestamp=datetime.now(timezone.utc).isoformat(),
            notice=(
                "This is an experimental model estimate. "
                "Historical financial and repayment features "
                "not supplied in the request are imputed using "
                "training-data medians. This output is not a "
                "real lending decision."
            ),
        )

    except (ValueError, RuntimeError):

        logger.exception("Prediction processing failed.")

        raise HTTPException(
            status_code=422, detail="Unable to process the supplied applicant data."
        )

    except Exception:

        logger.exception("Unexpected prediction error.")

        raise HTTPException(
            status_code=500, detail="An internal prediction error occurred."
        )


# ============================================================
# 17. GLOBAL EXCEPTION HANDLER
# ============================================================


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):

    logger.exception(
        "Unhandled application exception: %s",
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": ("An unexpected error occurred."),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )


# ============================================================
# 18. LOCAL EXECUTION
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.serving.app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
