"""
Credit Risk Prediction API
==========================

FastAPI service for Home Credit default prediction.

Features:
    - Model artifact loading and validation
    - Feature metadata validation
    - Pydantic V2 request validation
    - Training-consistent feature engineering
    - Categorical feature reconstruction
    - Positive-class probability extraction
    - Configurable decision threshold
    - Health and readiness endpoints
    - Structured logging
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
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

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
).expanduser()

MODEL_PATH_ENV = os.getenv("MODEL_PATH")

API_VERSION = "2.2.0"

MISSING_CATEGORY_TOKEN = "__MISSING__"

try:
    MODEL_THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.25"))
except ValueError as exc:
    raise ValueError("MODEL_THRESHOLD must be a valid number.") from exc

if not 0 <= MODEL_THRESHOLD <= 1:
    raise ValueError("MODEL_THRESHOLD must be between 0 and 1.")


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format=("%(asctime)s | %(levelname)s | " "%(name)s | %(message)s"),
)

logger = logging.getLogger("credit-risk-api")


# ============================================================
# 3. APPLICATION STATE
# ============================================================

model: Any = None

model_info: dict[str, Any] | None = None

feature_columns: list[str] = []

categorical_columns: list[str] = []

category_vocabularies: dict[str, list] = {}

feature_defaults: dict[str, Any] = {}

model_ready = False


# ============================================================
# 4. GENERAL HELPERS
# ============================================================


def safe_divide(
    numerator: float,
    denominator: float,
) -> float:
    """
    Perform safe division.

    Matches the training feature engineering behavior:
    zero denominators produce NaN rather than using
    denominator + 1.
    """

    if denominator == 0:
        return float("nan")

    result = numerator / denominator

    if not np.isfinite(result):
        return float("nan")

    return float(result)


def get_feature_value(
    feature_name: str,
    value: Any,
) -> Any:
    """
    Return a calculated feature when valid.

    Otherwise, use its training-derived default.
    """

    if feature_name not in feature_columns:
        return value

    if value is None:
        return feature_defaults[feature_name]

    try:
        if pd.isna(value):
            return feature_defaults[feature_name]
    except (TypeError, ValueError):
        pass

    if isinstance(value, (int, float, np.number)):
        if not np.isfinite(value):
            return feature_defaults[feature_name]

    return value


# ============================================================
# 5. MODEL PATH RESOLUTION
# ============================================================


def resolve_model_path(
    metadata: dict,
) -> Path:
    """
    Resolve model artifact location.

    Priority:
        1. MODEL_PATH environment variable
        2. best_model_info.json
        3. Metadata-selected model
        4. Default XGBoost model
    """

    if MODEL_PATH_ENV:

        path = Path(MODEL_PATH_ENV).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    best_info_path = MODELS_DIR / "best_model_info.json"

    if best_info_path.is_file():

        try:

            with best_info_path.open(
                "r",
                encoding="utf-8",
            ) as file:

                best_info = json.load(file)

            candidate = best_info.get("best_model_path")

            if candidate:

                path = Path(candidate)

                if not path.is_absolute():
                    path = PROJECT_ROOT / path

                if path.is_file():
                    return path.resolve()

        except (json.JSONDecodeError, OSError) as exc:

            logger.warning(
                "Unable to read best_model_info.json: %s",
                exc,
            )

    selected_model = str(
        metadata.get(
            "selected_model",
            metadata.get(
                "model_name",
                "xgboost",
            ),
        )
    ).lower()

    model_map = {
        "xgboost": "xgboost_model.pkl",
        "xgb": "xgboost_model.pkl",
        "lightgbm": "lightgbm_model.pkl",
        "lgbm": "lightgbm_model.pkl",
        "catboost": "catboost_model.pkl",
        "cat": "catboost_model.pkl",
    }

    filename = model_map.get(
        selected_model,
        f"{selected_model}_model.pkl",
    )

    return (MODELS_DIR / filename).resolve()


# ============================================================
# 6. METADATA VALIDATION
# ============================================================


def validate_metadata(
    metadata: dict,
) -> None:
    """
    Validate metadata required for model inference.
    """

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")

    required_keys = [
        "feature_columns",
        "feature_defaults",
    ]

    for key in required_keys:

        if key not in metadata:
            raise ValueError(f"Missing metadata field: {key}")

    columns = metadata["feature_columns"]

    defaults = metadata["feature_defaults"]

    categorical = metadata.get(
        "categorical_columns",
        [],
    )

    vocabularies = metadata.get(
        "category_vocabularies",
        {},
    )

    # --------------------------------------------------------
    # Feature columns
    # --------------------------------------------------------

    if not isinstance(columns, list) or not columns:
        raise ValueError("feature_columns must be a non-empty list.")

    if not all(isinstance(column, str) and column.strip() for column in columns):
        raise ValueError("Feature names must be non-empty strings.")

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate feature columns found.")

    # --------------------------------------------------------
    # Feature defaults
    # --------------------------------------------------------

    if not isinstance(defaults, dict):
        raise ValueError("feature_defaults must be a dictionary.")

    column_set = set(columns)

    missing_defaults = column_set - set(defaults)

    if missing_defaults:
        raise ValueError(f"Missing feature defaults: {sorted(missing_defaults)}")

    # --------------------------------------------------------
    # Categorical metadata
    # --------------------------------------------------------

    if not isinstance(categorical, list):
        raise ValueError("categorical_columns must be a list.")

    if not isinstance(vocabularies, dict):
        raise ValueError("category_vocabularies must be a dictionary.")

    if len(categorical) != len(set(categorical)):
        raise ValueError("Duplicate categorical columns found.")

    if not set(categorical).issubset(column_set):
        raise ValueError("Categorical columns must exist in feature_columns.")

    for column in categorical:

        if column not in vocabularies:
            raise ValueError(f"Missing vocabulary for {column}.")

        vocabulary = vocabularies[column]

        if not isinstance(vocabulary, list) or not vocabulary:
            raise ValueError(f"Invalid vocabulary for {column}.")

        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError(f"Duplicate categories for {column}.")

        if defaults[column] not in vocabulary:
            raise ValueError(
                f"Default value for {column} " "is not present in its vocabulary."
            )

    logger.info(
        "Metadata validated | Features=%d | Categorical=%d",
        len(columns),
        len(categorical),
    )


# ============================================================
# 7. MODEL LOADING
# ============================================================


def load_model_artifacts() -> None:
    """
    Load model and feature metadata.

    Model state is assigned only after successful validation.
    """

    global model
    global model_info
    global feature_columns
    global categorical_columns
    global category_vocabularies
    global feature_defaults
    global model_ready

    logger.info("Initializing credit risk prediction service.")

    if not METADATA_PATH.is_file():
        raise FileNotFoundError(f"Metadata file not found: {METADATA_PATH}")

    with METADATA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    validate_metadata(metadata)

    model_path = resolve_model_path(metadata)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    logger.info(
        "Loading model artifact: %s",
        model_path,
    )

    loaded_model = joblib.load(model_path)

    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError("Model must support predict_proba().")

    columns = metadata["feature_columns"]

    # --------------------------------------------------------
    # Validate feature count
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Validate feature names when available
    # --------------------------------------------------------

    model_feature_names = getattr(
        loaded_model,
        "feature_names_in_",
        None,
    )

    if model_feature_names is not None:

        if list(model_feature_names) != columns:
            raise ValueError(
                "Model feature names do not match metadata " "feature ordering."
            )

    # --------------------------------------------------------
    # Validate model classes
    # --------------------------------------------------------

    classes = getattr(
        loaded_model,
        "classes_",
        None,
    )

    if classes is None:
        raise ValueError("Model does not expose classes_.")

    if 1 not in list(classes):
        raise ValueError(
            f"Positive class 1 not found. " f"Available classes: {classes}"
        )

    # --------------------------------------------------------
    # Prepare metadata
    # --------------------------------------------------------

    new_categorical = metadata.get(
        "categorical_columns",
        [],
    )

    new_vocabularies = metadata.get(
        "category_vocabularies",
        {},
    )

    new_defaults = metadata["feature_defaults"]

    new_info = {
        "model_name": metadata.get(
            "model_name",
            metadata.get(
                "selected_model",
                "XGBoost",
            ),
        ),
        "model_version": metadata.get(
            "model_version",
            "1.0.0",
        ),
        "roc_auc": metadata.get(
            "oof_roc_auc",
            metadata.get("model_roc_auc"),
        ),
        "ks_statistic": metadata.get(
            "oof_ks",
            metadata.get("model_ks"),
        ),
        "n_features": len(columns),
        "model_file": model_path.name,
        "metadata_version": metadata.get(
            "metadata_version",
            "legacy",
        ),
    }

    # --------------------------------------------------------
    # Assign state
    # --------------------------------------------------------

    model = loaded_model

    feature_columns = list(columns)

    categorical_columns = list(new_categorical)

    category_vocabularies = dict(new_vocabularies)

    feature_defaults = dict(new_defaults)

    model_info = new_info

    model_ready = True

    logger.info(
        "Model loaded successfully | Model=%s | Features=%d",
        model_info["model_name"],
        len(feature_columns),
    )


# ============================================================
# 8. APPLICATION LIFECYCLE
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize model during application startup.
    """

    try:

        load_model_artifacts()

        logger.info("API startup successful.")

    except Exception:

        logger.exception("API initialization failed.")

        raise

    yield

    global model_ready

    model_ready = False

    logger.info("API shutdown completed.")


# ============================================================
# 9. FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Credit Risk Prediction API",
    description=("Machine learning API for estimating " "loan default probability."),
    version=API_VERSION,
    lifespan=lifespan,
)


# ============================================================
# 10. REQUEST VALIDATION
# ============================================================


class ApplicantData(BaseModel):
    """
    Simplified applicant information.

    Historical bureau, previous application and repayment
    features are unavailable through this request schema.

    Unavailable features use training-derived defaults.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    # --------------------------------------------------------
    # Demographics
    # --------------------------------------------------------

    age_years: float = Field(
        ...,
        ge=18,
        le=100,
    )

    gender: str = Field(
        ...,
        description="Gender: M or F.",
    )

    # --------------------------------------------------------
    # Financial information
    # --------------------------------------------------------

    amt_income_total: float = Field(
        ...,
        gt=0,
    )

    amt_credit: float = Field(
        ...,
        gt=0,
    )

    amt_annuity: float = Field(
        ...,
        gt=0,
    )

    amt_goods_price: float = Field(
        ...,
        gt=0,
    )

    # --------------------------------------------------------
    # External credit scores
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Employment
    # --------------------------------------------------------

    employed_years: float = Field(
        0,
        ge=0,
        le=60,
    )

    # --------------------------------------------------------
    # Family
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Field validation
    # --------------------------------------------------------

    @field_validator("gender")
    @classmethod
    def validate_gender(
        cls,
        value: str,
    ) -> str:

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
    def validate_finite_values(
        cls,
        value: float,
    ) -> float:

        if not np.isfinite(value):
            raise ValueError("Input must be a finite number.")

        return value

    @model_validator(mode="after")
    def validate_applicant(self):

        if self.employed_years > self.age_years:
            raise ValueError("Employment years cannot exceed applicant age.")

        if self.cnt_children > self.cnt_fam_members:
            raise ValueError("Number of children cannot exceed family members.")

        if self.amt_annuity > self.amt_income_total * 12:
            raise ValueError(
                "Annual loan annuity appears inconsistent " "with annual income."
            )

        return self


# ============================================================
# 11. RESPONSE SCHEMA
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
# 12. FEATURE ENGINEERING
# ============================================================


def prepare_features(
    data: ApplicantData,
) -> pd.DataFrame:
    """
    Prepare model features using training metadata.

    Important:
        - Uses the same feature formulas as
          application_features.py.
        - Preserves model feature ordering.
        - Uses training-derived defaults when a feature
          cannot be calculated from the request.
        - Reconstructs categorical columns using
          training vocabularies.
    """

    if not feature_columns:
        raise RuntimeError("Feature metadata is not initialized.")

    # --------------------------------------------------------
    # Initialize using training defaults
    # --------------------------------------------------------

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
    # Direct features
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
    }

    # CODE_GENDER is categorical in the normal
    # Home Credit preprocessing pipeline.
    #
    # For legacy numeric metadata, retain the original
    # F=0, M=1 mapping.

    if "CODE_GENDER" in feature_columns:

        if "CODE_GENDER" in categorical_columns:

            direct_features["CODE_GENDER"] = data.gender

        else:

            direct_features["CODE_GENDER"] = {
                "F": 0,
                "M": 1,
            }[data.gender]

    # --------------------------------------------------------
    # Financial ratios
    # Formulas match application_features.py
    # --------------------------------------------------------

    derived_features = {
        "CREDIT_INCOME_RATIO": safe_divide(
            credit,
            income,
        ),
        "ANNUITY_INCOME_RATIO": safe_divide(
            annuity,
            income,
        ),
        "CREDIT_TERM": safe_divide(
            credit,
            annuity,
        ),
        "CREDIT_GOODS_RATIO": safe_divide(
            credit,
            goods,
        ),
        "INCOME_PER_PERSON": safe_divide(
            income,
            family,
        ),
        "INCOME_PER_CHILD": safe_divide(
            income,
            children,
        ),
        "ANNUITY_CREDIT_RATIO": safe_divide(
            annuity,
            credit,
        ),
        "DOWN_PAYMENT_RATIO": safe_divide(
            goods - credit,
            goods,
        ),
        "INCOME_PER_FAMILY_MEMBER": safe_divide(
            income,
            family,
        ),
        # Employment features
        "EMPLOYMENT_RATIO": safe_divide(
            employed,
            age,
        ),
        "START_WORK_AGE": age - employed,
        "RETIREMENT_AGE_REMAINING": max(
            65 - age,
            0,
        ),
        "EMPLOYMENT_STABILITY": safe_divide(
            employed,
            age - 18,
        ),
    }

    # --------------------------------------------------------
    # External source features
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
            "EXT_SOURCE_1_SQUARED": (data.ext_source_1**2),
            "EXT_SOURCE_2_SQUARED": (data.ext_source_2**2),
            "EXT_SOURCE_3_SQUARED": (data.ext_source_3**2),
            "EXT_1_2": (data.ext_source_1 * data.ext_source_2),
            "EXT_1_3": (data.ext_source_1 * data.ext_source_3),
            "EXT_2_3": (data.ext_source_2 * data.ext_source_3),
        }
    )

    # --------------------------------------------------------
    # Assign calculated features
    # --------------------------------------------------------

    all_features = {
        **direct_features,
        **derived_features,
    }

    for column, value in all_features.items():

        if column not in feature_columns:
            continue

        features.loc[0, column] = get_feature_value(
            column,
            value,
        )

    # --------------------------------------------------------
    # Categorical feature reconstruction
    # --------------------------------------------------------

    for column in categorical_columns:

        vocabulary = category_vocabularies[column]

        value = features.loc[0, column]

        if pd.isna(value) or value not in vocabulary:

            if MISSING_CATEGORY_TOKEN in vocabulary:

                value = MISSING_CATEGORY_TOKEN

            else:

                value = feature_defaults[column]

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

    numeric_values = features[numeric_columns].to_numpy(
        dtype=np.float64,
    )

    if not np.isfinite(numeric_values).all():

        raise ValueError("Prepared features contain non-finite values.")

    # --------------------------------------------------------
    # Final schema validation
    # --------------------------------------------------------

    features = features[feature_columns]

    if features.shape[1] != len(feature_columns):

        raise ValueError("Feature count does not match model metadata.")

    if list(features.columns) != feature_columns:

        raise ValueError("Feature ordering does not match model metadata.")

    return features


# ============================================================
# 13. MODEL PREDICTION
# ============================================================


def predict_default_probability(
    features: pd.DataFrame,
) -> float:
    """
    Extract probability corresponding to positive class 1.
    """

    if model is None:
        raise RuntimeError("Model is not initialized.")

    if model_info is None:
        raise RuntimeError("Model information is unavailable.")

    prediction_features = features.copy()

    model_name = str(model_info["model_name"]).lower()

    # --------------------------------------------------------
    # CatBoost categorical handling
    # --------------------------------------------------------

    if "catboost" in model_name:

        for column in categorical_columns:

            prediction_features[column] = (
                prediction_features[column]
                .astype("object")
                .fillna(MISSING_CATEGORY_TOKEN)
                .astype(str)
            )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    probabilities = model.predict_proba(prediction_features)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probabilities.ndim != 2:
        raise ValueError("Unexpected prediction probability shape.")

    if probabilities.shape[0] != 1:
        raise ValueError("Expected exactly one prediction.")

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Positive class 1 is unavailable.")

    positive_index = classes.index(1)

    if positive_index >= probabilities.shape[1]:
        raise ValueError("Positive class index is invalid.")

    probability = float(probabilities[0, positive_index])

    if not np.isfinite(probability):
        raise ValueError("Model returned a non-finite probability.")

    if not 0 <= probability <= 1:
        raise ValueError("Probability is outside the valid range.")

    return probability


# ============================================================
# 14. RISK CLASSIFICATION
# ============================================================


def classify_risk(
    probability: float,
) -> str:
    """
    Convert default probability into a risk band.
    """

    if not 0 <= probability <= 1:
        raise ValueError("Probability must be between 0 and 1.")

    if probability < 0.10:
        return "LOW"

    if probability < 0.25:
        return "MEDIUM"

    if probability < 0.50:
        return "HIGH"

    return "VERY_HIGH"


# ============================================================
# 15. ROOT ENDPOINT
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
# 16. HEALTH ENDPOINT
# ============================================================


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "service": "credit-risk-api",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


# ============================================================
# 17. READINESS ENDPOINT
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
# 18. MODEL INFORMATION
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
# 19. PREDICTION ENDPOINT
# ============================================================


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(
    data: ApplicantData,
):

    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )

    try:

        # Step 1: Feature preparation

        features = prepare_features(data)

        # Step 2: Model prediction

        probability_default = predict_default_probability(features)

        # Step 3: Complementary probability

        probability_repaid = 1.0 - probability_default

        # Step 4: Risk classification

        risk_band = classify_risk(probability_default)

        # Step 5: Decision

        decision = "APPROVE" if probability_default < MODEL_THRESHOLD else "REJECT"

        # Step 6: Timestamp

        timestamp = datetime.now(timezone.utc).isoformat()

        logger.info(
            "Prediction generated | " "Default Probability=%.4f | Risk=%s",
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
            model_version=str(model_info["model_version"]),
            timestamp=timestamp,
            notice=(
                "This prediction uses a simplified applicant "
                "profile. Historical bureau, previous-loan and "
                "repayment features use training-derived defaults. "
                "The prediction should not be used as the sole "
                "basis for a real lending decision."
            ),
        )

    except HTTPException:
        raise

    except Exception:

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail=("Prediction failed due to " "an internal server error."),
        )


# ============================================================
# 20. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.serving.app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )
