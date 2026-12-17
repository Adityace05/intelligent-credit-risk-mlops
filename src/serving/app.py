"""
Credit Risk Prediction API
==========================

FastAPI inference service for Home Credit default prediction.

Responsibilities:
    - Load trained model and feature metadata.
    - Validate model and feature compatibility.
    - Accept complete engineered feature vectors.
    - Validate numeric and categorical features.
    - Preserve training feature ordering.
    - Return positive-class default probability.
    - Provide health and readiness endpoints.

Important:
    The API accepts engineered features, not a simplified
    applicant profile. All required features must be supplied.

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
from pydantic import BaseModel, ConfigDict, Field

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

API_VERSION = "3.0.0"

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

category_vocabularies: dict[str, list[str]] = {}

feature_defaults: dict[str, Any] = {}

missing_category_token = MISSING_CATEGORY_TOKEN

model_ready = False


# ============================================================
# 4. MODEL PATH RESOLUTION
# ============================================================


def resolve_model_path(
    metadata: dict[str, Any],
) -> Path:
    """
    Resolve model artifact location.

    Priority:
        1. MODEL_PATH environment variable.
        2. model_path recorded in metadata.
        3. Selected model name.
    """

    if MODEL_PATH_ENV:

        path = Path(MODEL_PATH_ENV).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    recorded_path = metadata.get("model_path")

    if isinstance(recorded_path, str) and recorded_path.strip():

        path = Path(recorded_path).expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        return path.resolve()

    model_name = (
        str(
            metadata.get(
                "selected_model",
                metadata.get("model_name", ""),
            )
        )
        .strip()
        .lower()
    )

    model_map = {
        "xgboost": "xgboost_model.pkl",
        "xgb": "xgboost_model.pkl",
        "lightgbm": "lightgbm_model.pkl",
        "lightgbm_tuned": "lightgbm_model.pkl",
        "catboost": "catboost_model.pkl",
    }

    filename = model_map.get(model_name)

    if filename is None:
        raise ValueError(f"Cannot resolve model artifact for: {model_name}")

    return (MODELS_DIR / filename).resolve()


# ============================================================
# 5. METADATA VALIDATION
# ============================================================


def validate_metadata(
    metadata: dict[str, Any],
) -> None:
    """Validate metadata required for inference."""

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")

    required_keys = (
        "feature_columns",
        "feature_defaults",
    )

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

    if not isinstance(columns, list) or not columns:
        raise ValueError("feature_columns must be a non-empty list.")

    if not all(isinstance(column, str) and column.strip() for column in columns):
        raise ValueError("Feature names must be non-empty strings.")

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate feature columns detected.")

    if not isinstance(defaults, dict):
        raise ValueError("feature_defaults must be a dictionary.")

    if not isinstance(categorical, list):
        raise ValueError("categorical_columns must be a list.")

    if not isinstance(vocabularies, dict):
        raise ValueError("category_vocabularies must be a dictionary.")

    feature_set = set(columns)

    categorical_set = set(categorical)

    if not categorical_set.issubset(feature_set):
        raise ValueError("Categorical columns must belong to feature_columns.")

    missing_defaults = feature_set - set(defaults)

    if missing_defaults:
        raise ValueError(
            "Missing feature defaults: " f"{sorted(missing_defaults)[:20]}"
        )

    missing_vocabularies = categorical_set - set(vocabularies)

    if missing_vocabularies:
        raise ValueError(
            "Missing category vocabularies: " f"{sorted(missing_vocabularies)}"
        )

    token = metadata.get(
        "missing_category_token",
        MISSING_CATEGORY_TOKEN,
    )

    if not isinstance(token, str) or not token:
        raise ValueError("Invalid missing_category_token.")

    for column in columns:

        value = defaults[column]

        if column in categorical_set:

            vocabulary = vocabularies[column]

            if not isinstance(vocabulary, list) or not vocabulary:
                raise ValueError(f"Invalid vocabulary for {column}.")

            if len(vocabulary) != len(set(vocabulary)):
                raise ValueError(f"Duplicate categories for {column}.")

            if not all(isinstance(category, str) for category in vocabulary):
                raise ValueError(f"Categories for {column} must be strings.")

            if value not in vocabulary:
                raise ValueError(f"Default for {column} is not in its vocabulary.")

            if token not in vocabulary:
                raise ValueError(f"Missing category token absent from {column}.")

        else:

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float),
            ):
                raise ValueError(f"Numeric default for {column} must be numeric.")

            if not np.isfinite(float(value)):
                raise ValueError(f"Non-finite default for {column}.")

    declared_count = metadata.get("n_features")

    if declared_count is not None:

        if declared_count != len(columns):
            raise ValueError("n_features does not match feature_columns.")

    logger.info(
        "Metadata validated | Features=%d | Categorical=%d",
        len(columns),
        len(categorical),
    )


# ============================================================
# 6. MODEL VALIDATION
# ============================================================


def validate_loaded_model(
    loaded_model: Any,
    columns: list[str],
) -> None:
    """Validate model compatibility with metadata."""

    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError("Model must implement predict_proba().")

    expected_features = getattr(
        loaded_model,
        "n_features_in_",
        None,
    )

    if expected_features is not None:

        if expected_features != len(columns):
            raise ValueError(
                f"Model expects {expected_features} features, "
                f"but metadata contains {len(columns)}."
            )

    model_feature_names = getattr(
        loaded_model,
        "feature_names_in_",
        None,
    )

    if model_feature_names is not None:

        if list(model_feature_names) != columns:
            raise ValueError("Model feature names do not match metadata.")

    classes = getattr(
        loaded_model,
        "classes_",
        None,
    )

    if classes is None:
        raise ValueError("Model does not expose classes_.")

    if 1 not in list(classes):
        raise ValueError(f"Positive class 1 not found. Classes: {classes}")


# ============================================================
# 7. MODEL LOADING
# ============================================================


def load_model_artifacts() -> None:
    """
    Load model and metadata.

    Application state is updated only after successful
    validation.
    """

    global model
    global model_info
    global feature_columns
    global categorical_columns
    global category_vocabularies
    global feature_defaults
    global missing_category_token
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
        "Loading model: %s",
        model_path,
    )

    loaded_model = joblib.load(model_path)

    columns = metadata["feature_columns"]

    validate_loaded_model(
        loaded_model,
        columns,
    )

    new_info = {
        "model_name": metadata.get(
            "selected_model",
            metadata.get("model_name", "unknown"),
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

    # Update state only after all checks pass.

    model = loaded_model

    model_info = new_info

    feature_columns = list(columns)

    categorical_columns = list(metadata.get("categorical_columns", []))

    category_vocabularies = dict(metadata.get("category_vocabularies", {}))

    feature_defaults = dict(metadata["feature_defaults"])

    missing_category_token = metadata.get(
        "missing_category_token",
        MISSING_CATEGORY_TOKEN,
    )

    model_ready = True

    logger.info(
        "Model loaded | Name=%s | Features=%d",
        model_info["model_name"],
        len(feature_columns),
    )


# ============================================================
# 8. APPLICATION LIFECYCLE
# ============================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize model during startup."""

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
    description=(
        "Credit default probability prediction using "
        "a trained machine learning model."
    ),
    version=API_VERSION,
    lifespan=lifespan,
)


# ============================================================
# 10. REQUEST SCHEMA
# ============================================================


class PredictionRequest(BaseModel):
    """
    Complete engineered feature vector.

    The caller must provide every feature expected by
    the trained model.
    """

    model_config = ConfigDict(
        extra="forbid",
    )

    features: dict[str, Any] = Field(
        ...,
        description=("Dictionary containing all engineered model features."),
    )


# ============================================================
# 11. RESPONSE SCHEMA
# ============================================================


class PredictionResponse(BaseModel):

    model_config = ConfigDict(
        protected_namespaces=(),
    )

    probability_default: float

    probability_repaid: float

    risk_band: str

    risk_flag: str

    model_name: str

    model_version: str

    timestamp: str

    notice: str


# ============================================================
# 12. FEATURE PREPARATION
# ============================================================


def prepare_features(
    input_features: dict[str, Any],
) -> pd.DataFrame:
    """
    Validate and prepare a complete feature vector.

    No training defaults are silently substituted.
    """

    if not feature_columns:
        raise RuntimeError("Feature metadata is not initialized.")

    if not isinstance(input_features, dict):
        raise ValueError("features must be a dictionary.")

    expected = set(feature_columns)

    supplied = set(input_features)

    missing = expected - supplied

    unexpected = supplied - expected

    if missing:
        raise ValueError("Missing required features: " f"{sorted(missing)[:30]}")

    if unexpected:
        raise ValueError("Unexpected features supplied: " f"{sorted(unexpected)[:30]}")

    row = {}

    # --------------------------------------------------------
    # Numeric features
    # --------------------------------------------------------

    for column in feature_columns:

        value = input_features[column]

        if value is None:
            raise ValueError(f"Feature '{column}' cannot be null.")

        if column in categorical_columns:

            if not isinstance(value, str):
                raise ValueError(f"Categorical feature '{column}' " "must be a string.")

            vocabulary = category_vocabularies[column]

            if value not in vocabulary:
                raise ValueError(
                    f"Invalid category '{value}' for '{column}'. "
                    f"Expected one of: {vocabulary[:20]}"
                )

            row[column] = value

        else:

            if isinstance(value, bool):
                raise ValueError(f"Feature '{column}' must be numeric.")

            try:
                numeric_value = float(value)

            except (TypeError, ValueError) as exc:
                raise ValueError(f"Feature '{column}' must be numeric.") from exc

            if not np.isfinite(numeric_value):
                raise ValueError(f"Feature '{column}' must be finite.")

            row[column] = numeric_value

    features = pd.DataFrame(
        [row],
        columns=feature_columns,
    )

    # --------------------------------------------------------
    # Categorical conversion
    # --------------------------------------------------------

    for column in categorical_columns:

        features[column] = pd.Categorical(
            features[column],
            categories=category_vocabularies[column],
        )

    # --------------------------------------------------------
    # Final validation
    # --------------------------------------------------------

    if list(features.columns) != feature_columns:
        raise ValueError("Feature ordering does not match training metadata.")

    if features.shape[1] != len(feature_columns):
        raise ValueError("Feature count does not match model metadata.")

    return features


# ============================================================
# 13. MODEL PREDICTION
# ============================================================


def predict_default_probability(
    features: pd.DataFrame,
) -> float:
    """Return probability corresponding to class 1."""

    if model is None:
        raise RuntimeError("Model is not initialized.")

    if model_info is None:
        raise RuntimeError("Model information is unavailable.")

    prediction_features = features.copy()

    model_name = str(model_info["model_name"]).lower()

    # CatBoost expects categorical values as strings.
    if "catboost" in model_name:

        for column in categorical_columns:

            prediction_features[column] = (
                prediction_features[column].astype("object").astype(str)
            )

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
        raise ValueError("Invalid positive class index.")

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
    """Classify predicted default probability."""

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
    request: PredictionRequest,
):

    if not model_ready:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )

    try:

        # Step 1: Validate complete feature vector.

        features = prepare_features(request.features)

        # Step 2: Predict default probability.

        probability_default = predict_default_probability(features)

        # Step 3: Calculate complementary probability.

        probability_repaid = 1.0 - probability_default

        # Step 4: Risk classification.

        risk_band = classify_risk(probability_default)

        # Step 5: Risk flag.

        risk_flag = (
            "REVIEW" if probability_default >= MODEL_THRESHOLD else "NOT_FLAGGED"
        )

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
            risk_band=risk_band,
            risk_flag=risk_flag,
            model_name=str(model_info["model_name"]),
            model_version=str(model_info["model_version"]),
            timestamp=timestamp,
            notice=(
                "This is a machine learning risk estimate, "
                "not a lending decision. The output should "
                "not be used as the sole basis for approving "
                "or rejecting a loan."
            ),
        )

    except HTTPException:
        raise

    except ValueError as exc:

        logger.warning(
            "Invalid prediction request: %s",
            exc,
        )

        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail=("Prediction failed due to an internal error."),
        ) from exc


# ============================================================
# 20. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        "src.serving.app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
