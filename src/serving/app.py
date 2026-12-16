"""
Credit Risk Prediction API
==========================

Production-oriented FastAPI service for credit default prediction.

Features:
- Dynamic model loading
- Metadata-driven feature preparation
- Native categorical feature support
- Pydantic request validation
- Health and readiness endpoints
- Structured logging
- Configurable decision threshold
- Safe exception handling

Run:
    uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

METADATA_PATH = Path(
    os.getenv(
        "FEATURE_METADATA_PATH",
        str(MODELS_DIR / "feature_metadata.json"),
    )
)

MODEL_PATH_ENV = os.getenv("MODEL_PATH")

MODEL_THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.25"))

API_VERSION = "2.0.0"

MISSING_CATEGORY_TOKEN = "__MISSING__"

# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format=("%(asctime)s | %(levelname)s | " "%(name)s | %(message)s"),
)

logger = logging.getLogger("credit-risk-api")


# ============================================================
# 3. GLOBAL STATE
# ============================================================

model = None
model_info: dict[str, Any] | None = None

feature_columns: list[str] = []
categorical_columns: list[str] = []

category_vocabularies: dict[str, list] = {}
feature_defaults: dict[str, Any] = {}

model_ready = False


# ============================================================
# 4. MODEL PATH RESOLUTION
# ============================================================


def resolve_model_path(metadata: dict) -> Path:
    """
    Resolve the model artifact path.

    Priority:
    1. MODEL_PATH environment variable
    2. best_model_path from best_model_info.json
    3. Standard model filename
    """

    if MODEL_PATH_ENV:
        path = Path(MODEL_PATH_ENV)

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path

    best_info_path = MODELS_DIR / "best_model_info.json"

    if best_info_path.exists():

        with best_info_path.open("r", encoding="utf-8") as file:
            best_info = json.load(file)

        candidate = best_info.get("best_model_path")

        if candidate:

            path = Path(candidate)

            if not path.is_absolute():
                path = PROJECT_ROOT / path

            if path.exists():
                return path

    selected_model = str(
        metadata.get("selected_model") or metadata.get("model_name") or "xgboost"
    ).lower()

    filename_map = {
        "xgboost": "xgboost_model.pkl",
        "lightgbm": "lightgbm_model.pkl",
        "catboost": "catboost_model.pkl",
    }

    filename = filename_map.get(
        selected_model,
        f"{selected_model}_model.pkl",
    )

    return MODELS_DIR / filename


# ============================================================
# 5. METADATA VALIDATION
# ============================================================


def validate_metadata(metadata: dict) -> None:
    """Validate metadata required for model inference."""

    required_keys = [
        "feature_columns",
        "categorical_columns",
        "category_vocabularies",
        "feature_defaults",
    ]

    for key in required_keys:

        if key not in metadata:
            raise ValueError(f"Missing metadata field: {key}")

    columns = metadata["feature_columns"]
    categorical = metadata["categorical_columns"]
    vocabularies = metadata["category_vocabularies"]
    defaults = metadata["feature_defaults"]

    if not isinstance(columns, list) or not columns:
        raise ValueError("Invalid feature_columns.")

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate feature columns found.")

    if not isinstance(categorical, list):
        raise ValueError("Invalid categorical_columns.")

    if not isinstance(vocabularies, dict):
        raise ValueError("Invalid category_vocabularies.")

    if not isinstance(defaults, dict):
        raise ValueError("Invalid feature_defaults.")

    column_set = set(columns)

    if not set(categorical).issubset(column_set):
        raise ValueError("Categorical columns must be included in feature_columns.")

    if not column_set.issubset(set(defaults)):
        missing = column_set - set(defaults)

        raise ValueError(f"Missing feature defaults: {sorted(missing)}")

    for column in categorical:

        if column not in vocabularies:
            raise ValueError(f"Missing category vocabulary for {column}")

        vocabulary = vocabularies[column]

        if not isinstance(vocabulary, list) or not vocabulary:
            raise ValueError(f"Invalid category vocabulary for {column}")

        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError(f"Duplicate categories for {column}")

        if defaults[column] not in vocabulary:
            raise ValueError(
                f"Default category for {column} " "is not present in its vocabulary."
            )

    logger.info(
        "Metadata validated | Features=%d | Categorical=%d",
        len(columns),
        len(categorical),
    )


# ============================================================
# 6. MODEL LOADING
# ============================================================


def load_model_artifacts() -> None:
    """Load and validate model and feature metadata."""

    global model
    global model_info
    global feature_columns
    global categorical_columns
    global category_vocabularies
    global feature_defaults
    global model_ready

    logger.info("Initializing prediction service.")

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    validate_metadata(metadata)

    model_path = resolve_model_path(metadata)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    loaded_model = joblib.load(model_path)

    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError("Loaded model does not support predict_proba().")

    columns = metadata["feature_columns"]

    # Validate model feature count when available.
    expected_features = getattr(
        loaded_model,
        "n_features_in_",
        None,
    )

    if expected_features is not None and expected_features != len(columns):
        raise ValueError(
            f"Model expects {expected_features} features, "
            f"but metadata contains {len(columns)}."
        )

    # Validate positive class.
    classes = getattr(loaded_model, "classes_", None)

    if classes is not None and 1 not in list(classes):
        raise ValueError(f"Positive class 1 not found. Classes: {classes}")

    # Assign validated state.
    model = loaded_model

    feature_columns = columns

    categorical_columns = metadata["categorical_columns"]

    category_vocabularies = metadata["category_vocabularies"]

    feature_defaults = metadata["feature_defaults"]

    model_info = {
        "model_name": metadata.get(
            "model_name",
            metadata.get("selected_model", "Unknown"),
        ),
        "model_version": metadata.get(
            "model_version",
            "1.0.0",
        ),
        "roc_auc": metadata.get("oof_roc_auc"),
        "ks_statistic": metadata.get("oof_ks"),
        "n_features": len(feature_columns),
        "model_file": model_path.name,
        "metadata_version": metadata.get(
            "metadata_version",
            "unknown",
        ),
    }

    model_ready = True

    logger.info(
        "Model loaded successfully | Model=%s | Features=%d",
        model_info["model_name"],
        len(feature_columns),
    )


# ============================================================
# 7. APPLICATION LIFECYCLE
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):

    try:
        load_model_artifacts()

        logger.info("API startup successful.")

    except Exception:
        logger.exception("API startup failed during model initialization.")
        raise

    yield

    global model_ready
    model_ready = False

    logger.info("API shutdown completed.")


# ============================================================
# 8. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Credit Risk Prediction API",
    description=(
        "Machine learning API for estimating loan default "
        "probability using an engineered credit-risk model."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# ============================================================
# 9. REQUEST SCHEMA
# ============================================================


class ApplicantData(BaseModel):
    """
    Simplified applicant information.

    Historical bureau, previous application and repayment
    features are not collected by this API.

    Unavailable features use training-derived defaults.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    # Demographics

    age_years: float = Field(
        ...,
        ge=18,
        le=100,
        description="Applicant age in years.",
    )

    gender: str = Field(
        ...,
        description="Gender: M or F.",
    )

    # Financial information

    amt_income_total: float = Field(
        ...,
        gt=0,
        description="Annual income.",
    )

    amt_credit: float = Field(
        ...,
        gt=0,
        description="Requested credit amount.",
    )

    amt_annuity: float = Field(
        ...,
        gt=0,
        description="Annual loan annuity.",
    )

    amt_goods_price: float = Field(
        ...,
        gt=0,
        description="Price of goods.",
    )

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
    def validate_gender(cls, value: str) -> str:

        value = value.upper()

        if value not in {"M", "F"}:
            raise ValueError("Gender must be M or F.")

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
    def validate_finite_values(cls, value: float) -> float:

        if not np.isfinite(value):
            raise ValueError("Input must be a finite number.")

        return value

    @field_validator(
        "employed_years",
    )
    @classmethod
    def validate_employment_age(
        cls,
        value: float,
        info,
    ) -> float:

        age = info.data.get("age_years")

        if age is not None and value > age:
            raise ValueError("Employment years cannot exceed applicant age.")

        return value


# ============================================================
# 10. RESPONSE SCHEMA
# ============================================================


class PredictionResponse(BaseModel):

    model_config = ConfigDict(
        protected_namespaces=(),
    )

    probability_default: float
    probability_repaid: float

    decision: str
    risk_band: str

    model_version: str
    timestamp: str

    notice: str


# ============================================================
# 11. FEATURE ENGINEERING
# ============================================================


def safe_divide(
    numerator: float,
    denominator: float,
) -> float:
    """Division with zero-denominator protection."""

    return float(numerator / denominator) if denominator != 0 else 0.0


def prepare_features(
    data: ApplicantData,
) -> pd.DataFrame:
    """
    Construct model input using training metadata.

    Feature order and categorical vocabularies are taken
    directly from feature_metadata.json.
    """

    if not feature_columns:
        raise RuntimeError("Feature metadata is not initialized.")

    # Start with training-derived defaults.
    features = pd.DataFrame(
        [feature_defaults],
        columns=feature_columns,
    )

    income = data.amt_income_total
    credit = data.amt_credit
    annuity = data.amt_annuity
    goods = data.amt_goods_price

    family = data.cnt_fam_members
    children = data.cnt_children

    age = data.age_years
    employed = data.employed_years

    # --------------------------------------------------------
    # Direct feature mapping
    # --------------------------------------------------------

    direct_features = {
        "AMT_INCOME_TOTAL": income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "CNT_FAM_MEMBERS": family,
        "CNT_CHILDREN": children,
        "EXT_SOURCE_1": data.ext_source_1,
        "EXT_SOURCE_2": data.ext_source_2,
        "EXT_SOURCE_3": data.ext_source_3,
        "AGE_YEARS": age,
        "EMPLOYED_YEARS": employed,
        "DAYS_BIRTH": -age * 365.25,
        "DAYS_EMPLOYED": -employed * 365.25,
        "CODE_GENDER": data.gender,
    }

    # --------------------------------------------------------
    # Derived financial features
    # Formulas match application feature engineering.
    # --------------------------------------------------------

    derived_features = {
        "CREDIT_INCOME_RATIO": safe_divide(
            credit,
            income + 1,
        ),
        "ANNUITY_INCOME_RATIO": safe_divide(
            annuity,
            income + 1,
        ),
        "CREDIT_TERM": safe_divide(
            credit,
            annuity + 1,
        ),
        "CREDIT_GOODS_RATIO": safe_divide(
            credit,
            goods + 1,
        ),
        "INCOME_PER_PERSON": safe_divide(
            income,
            family + 1,
        ),
        "INCOME_PER_CHILD": safe_divide(
            income,
            children + 1,
        ),
        "ANNUITY_CREDIT_RATIO": safe_divide(
            annuity,
            credit + 1,
        ),
        "DOWN_PAYMENT_RATIO": safe_divide(
            goods - credit,
            goods + 1,
        ),
        "INCOME_PER_FAMILY_MEMBER": safe_divide(
            income,
            family + 1,
        ),
        "EMPLOYMENT_RATIO": safe_divide(
            employed,
            age + 1,
        ),
        "START_WORK_AGE": age - employed,
        "AGE_AT_ID_PUBLISH": age,
        "RETIREMENT_AGE_REMAINING": 65 - age,
        "EMPLOYMENT_STABILITY": safe_divide(
            employed,
            age - 18 + 1,
        ),
    }

    # --------------------------------------------------------
    # External source score features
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
    # Assign supplied and engineered features
    # --------------------------------------------------------

    all_features = {
        **direct_features,
        **derived_features,
    }

    for column, value in all_features.items():

        if column in feature_columns:
            features.loc[0, column] = value

    # --------------------------------------------------------
    # Categorical feature reconstruction
    # --------------------------------------------------------

    for column in categorical_columns:

        vocabulary = category_vocabularies[column]

        value = features.loc[0, column]

        if pd.isna(value) or value not in vocabulary:
            value = (
                MISSING_CATEGORY_TOKEN
                if MISSING_CATEGORY_TOKEN in vocabulary
                else feature_defaults[column]
            )

        features[column] = pd.Categorical(
            [value],
            categories=vocabulary,
        )

    # --------------------------------------------------------
    # Numeric feature validation
    # --------------------------------------------------------

    numeric_columns = [
        column for column in feature_columns if column not in categorical_columns
    ]

    for column in numeric_columns:

        features[column] = pd.to_numeric(
            features[column],
            errors="coerce",
        )

    features[numeric_columns] = features[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if features[numeric_columns].isnull().any().any():
        raise ValueError("Prepared numeric features contain missing values.")

    numeric_values = features[numeric_columns].to_numpy(dtype=np.float64)

    if not np.isfinite(numeric_values).all():
        raise ValueError("Prepared features contain non-finite numeric values.")

    # Preserve exact training feature order.
    features = features[feature_columns]

    return features


# ============================================================
# 12. MODEL PREDICTION
# ============================================================


def predict_default_probability(
    features: pd.DataFrame,
) -> float:
    """Return positive-class default probability."""

    if model is None:
        raise RuntimeError("Model is not initialized.")

    # CatBoost requires categorical values as strings.
    model_name = model_info["model_name"].lower() if model_info else ""

    prediction_features = features.copy()

    if "catboost" in model_name:

        for column in categorical_columns:

            prediction_features[column] = (
                prediction_features[column]
                .astype("object")
                .fillna(MISSING_CATEGORY_TOKEN)
                .astype(str)
            )

    probabilities = model.predict_proba(prediction_features)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Positive class 1 is not available.")

    positive_index = classes.index(1)

    probability = float(probabilities[0][positive_index])

    if not np.isfinite(probability):
        raise ValueError("Model returned an invalid probability.")

    if not 0 <= probability <= 1:
        raise ValueError("Probability is outside the valid range.")

    return probability


# ============================================================
# 13. RISK CLASSIFICATION
# ============================================================


def classify_risk(probability: float) -> str:

    if probability < 0.10:
        return "LOW"

    if probability < 0.25:
        return "MEDIUM"

    if probability < 0.50:
        return "HIGH"

    return "VERY_HIGH"


# ============================================================
# 14. ROOT ENDPOINT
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
# 15. HEALTH ENDPOINT
# ============================================================


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "credit-risk-api",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# 16. READINESS ENDPOINT
# ============================================================


@app.get("/ready")
def readiness():

    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail="Model is not ready.",
        )

    return {
        "status": "ready",
        "model_loaded": model is not None,
        "model_name": model_info["model_name"],
        "n_features": len(feature_columns),
    }


# ============================================================
# 17. MODEL INFORMATION
# ============================================================


@app.get("/model/info")
def get_model_info():

    if not model_ready or model_info is None:
        raise HTTPException(
            status_code=503,
            detail="Model information is unavailable.",
        )

    return {
        **model_info,
        "decision_threshold": MODEL_THRESHOLD,
        "api_version": API_VERSION,
    }


# ============================================================
# 18. PREDICTION ENDPOINT
# ============================================================


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(data: ApplicantData):

    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )

    try:

        features = prepare_features(data)

        probability_default = predict_default_probability(features)

        probability_repaid = 1.0 - probability_default

        risk_band = classify_risk(probability_default)

        decision = "APPROVE" if probability_default < MODEL_THRESHOLD else "REJECT"

        timestamp = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Prediction generated | " "Default Probability=%.4f | " "Risk=%s",
            probability_default,
            risk_band,
        )

        return PredictionResponse(
            probability_default=round(
                probability_default,
                4,
            ),
            probability_repaid=round(
                probability_repaid,
                4,
            ),
            decision=decision,
            risk_band=risk_band,
            model_version=model_info["model_version"],
            timestamp=timestamp,
            notice=(
                "This prediction uses a simplified applicant profile. "
                "Historical bureau, previous-loan and repayment features "
                "are populated using training-derived defaults. "
                "This output should not be used as the sole basis "
                "for a real lending decision."
            ),
        )

    except HTTPException:
        raise

    except Exception as exc:

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc


# ============================================================
# 19. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.serving.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
