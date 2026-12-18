"""
Credit Risk Prediction API
==========================

FastAPI inference service for Home Credit default prediction.

Responsibilities:
    - Load trained model and feature metadata.
    - Validate model and feature compatibility.
    - Validate applicant inputs and engineered feature vectors.
    - Reconstruct training-consistent features and categoricals.
    - Preserve training feature ordering.
    - Return positive-class default probability.
    - Provide health and readiness endpoints.

Run:
    uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid

from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from fastapi import FastAPI, HTTPException, Request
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

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def _load_serving_config() -> dict[str, Any]:
    """Load optional serving defaults from configs/config.yaml."""
    if not CONFIG_PATH.is_file():
        return {}
    try:
        with CONFIG_PATH.open("r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        serving_cfg = data.get("serving", {})
        return serving_cfg if isinstance(serving_cfg, dict) else {}
    except Exception:
        return {}


_SERVING_CFG = _load_serving_config()

METADATA_PATH = Path(
    os.getenv(
        "FEATURE_METADATA_PATH",
        str(PROJECT_ROOT / _SERVING_CFG.get("metadata_file", "models/feature_metadata.json")),
    )
).expanduser()

MODEL_PATH_ENV = os.getenv("MODEL_PATH")

API_VERSION = "3.0.0"

MAX_BATCH_SIZE = 100

MISSING_CATEGORY_TOKEN = "__MISSING__"

SUPPORTED_MODEL_FILES = {
    "xgboost": "xgboost_model.pkl",
    "xgb": "xgboost_model.pkl",
    "lightgbm": "lightgbm_model.pkl",
    "lgbm": "lightgbm_model.pkl",
    "lightgbm_tuned": "lightgbm_tuned_model.pkl",
    "lightgbm_baseline": "lightgbm_baseline_model.pkl",
    "catboost": "catboost_model.pkl",
}

try:
    MODEL_THRESHOLD = float(
        os.getenv("MODEL_THRESHOLD", str(_SERVING_CFG.get("threshold", 0.25)))
    )
except ValueError as exc:
    raise ValueError("MODEL_THRESHOLD must be a valid number.") from exc

if not np.isfinite(MODEL_THRESHOLD) or not 0 <= MODEL_THRESHOLD <= 1:
    raise ValueError("MODEL_THRESHOLD must be between 0 and 1.")


# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", str(_SERVING_CFG.get("log_level", "INFO"))).upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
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


class _ServiceMetrics:
    """Thread-safe in-memory operational telemetry for the serving API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.requests_total = 0
        self.predictions_total = 0
        self.errors_total = 0
        self.decisions = {"APPROVE": 0, "REJECT": 0}
        self.risk_bands = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "VERY_HIGH": 0}
        self.latencies_ms: deque[float] = deque(maxlen=1000)

    def record_request(self, latency_ms: float, status_code: int) -> None:
        with self._lock:
            self.requests_total += 1
            self.latencies_ms.append(latency_ms)
            if status_code >= 500:
                self.errors_total += 1

    def record_prediction(self, decision: str, risk_band: str) -> None:
        with self._lock:
            self.predictions_total += 1
            if decision in self.decisions:
                self.decisions[decision] += 1
            if risk_band in self.risk_bands:
                self.risk_bands[risk_band] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self.latencies_ms)
            avg_latency = float(np.mean(samples)) if samples else 0.0
            p95_latency = float(np.percentile(samples, 95)) if samples else 0.0
            return {
                "uptime_seconds": round(time.monotonic() - self.started_at, 2),
                "requests_total": self.requests_total,
                "predictions_total": self.predictions_total,
                "errors_total": self.errors_total,
                "decisions": dict(self.decisions),
                "risk_bands": dict(self.risk_bands),
                "avg_latency_ms": round(avg_latency, 3),
                "p95_latency_ms": round(p95_latency, 3),
            }


service_metrics = _ServiceMetrics()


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
    zero denominators and non-finite results produce NaN.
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
    Return a calculated feature when valid, otherwise fall back
    to its training-derived default.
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


def _infer_model_name(
    metadata: dict[str, Any],
    loaded_model: Any,
    model_path: Path,
) -> str:
    """Determine a human-readable model name from metadata or artifact."""

    for key in ("selected_model", "model_name"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()

    stem = model_path.stem.lower()
    if "xgboost" in stem or "xgb" in stem:
        return "XGBoost"
    if "lightgbm" in stem or "lgb" in stem:
        return "LightGBM"
    if "catboost" in stem or "cat" in stem:
        return "CatBoost"

    return type(loaded_model).__name__


# ============================================================
# 5. MODEL PATH RESOLUTION
# ============================================================


def _resolve_relative_path(raw_path: str) -> Path:
    """Resolve a path relative to PROJECT_ROOT if not absolute."""

    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def resolve_model_path(
    metadata: dict[str, Any],
) -> Path:
    """
    Resolve model artifact location.

    Priority:
        1. MODEL_PATH environment variable.
        2. model_path recorded in metadata.
        3. best_model_info.json / best_tuned_model_info.json.
        4. Selected model name in metadata.
        5. Single supported artifact in models directory.
    """

    if MODEL_PATH_ENV:
        return _resolve_relative_path(MODEL_PATH_ENV)

    recorded_path = metadata.get("model_path")
    if isinstance(recorded_path, str) and recorded_path.strip():
        return _resolve_relative_path(recorded_path)

    for info_filename in ("best_model_info.json", "best_tuned_model_info.json"):
        info_path = MODELS_DIR / info_filename
        if not info_path.is_file():
            continue
        try:
            with info_path.open("r", encoding="utf-8") as file:
                best_info = json.load(file)
            candidate = best_info.get("best_model_path") or best_info.get("model_path")
            if isinstance(candidate, str) and candidate.strip():
                resolved = _resolve_relative_path(candidate)
                if resolved.is_file():
                    return resolved
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Unable to read %s: %s", info_filename, exc)

    model_name = (
        str(
            metadata.get(
                "selected_model",
                metadata.get("model_name", ""),
            )
        )
        .strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    if model_name:
        filename = SUPPORTED_MODEL_FILES.get(model_name)
        if filename is None:
            raise ValueError(f"Cannot resolve model artifact for: {model_name}")
        return (MODELS_DIR / filename).resolve()

    # Legacy metadata without model name: infer when unambiguous in MODELS_DIR.
    candidates = [
        (MODELS_DIR / filename).resolve()
        for filename in dict.fromkeys(SUPPORTED_MODEL_FILES.values())
        if (MODELS_DIR / filename).is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]

    default_path = (MODELS_DIR / "xgboost_model.pkl").resolve()
    if default_path.is_file():
        return default_path

    raise ValueError("Cannot resolve model artifact from metadata or models directory.")


# ============================================================
# 6. METADATA VALIDATION
# ============================================================


def validate_metadata(
    metadata: dict[str, Any],
) -> None:
    """Validate metadata required for inference."""

    if not isinstance(metadata, dict):
        raise ValueError("Metadata must be a JSON object.")

    for key in ("feature_columns", "feature_defaults"):
        if key not in metadata:
            raise ValueError(f"Missing metadata field: {key}")

    columns = metadata["feature_columns"]
    defaults = metadata["feature_defaults"]
    categorical = metadata.get("categorical_columns", [])
    vocabularies = metadata.get("category_vocabularies", {})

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

    if len(categorical) != len(set(categorical)):
        raise ValueError("Duplicate categorical columns detected.")

    if not isinstance(vocabularies, dict):
        raise ValueError("category_vocabularies must be a dictionary.")

    feature_set = set(columns)
    categorical_set = set(categorical)

    if not categorical_set.issubset(feature_set):
        raise ValueError("Categorical columns must belong to feature_columns.")

    missing_defaults = feature_set - set(defaults)
    if missing_defaults:
        raise ValueError(f"Missing feature defaults: {sorted(missing_defaults)[:20]}")

    missing_vocabularies = categorical_set - set(vocabularies)
    if missing_vocabularies:
        raise ValueError(
            f"Missing category vocabularies: {sorted(missing_vocabularies)}"
        )

    token = metadata.get("missing_category_token", MISSING_CATEGORY_TOKEN)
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
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"Numeric default for {column} must be numeric.")

            if not np.isfinite(float(value)):
                raise ValueError(f"Non-finite default for {column}.")

    declared_count = metadata.get("n_features")
    if declared_count is not None:
        if isinstance(declared_count, bool) or declared_count != len(columns):
            raise ValueError("n_features does not match feature_columns.")

    logger.info(
        "Metadata validated | Features=%d | Categorical=%d",
        len(columns),
        len(categorical),
    )


# ============================================================
# 7. MODEL VALIDATION
# ============================================================


def validate_loaded_model(
    loaded_model: Any,
    columns: list[str],
) -> None:
    """Validate model compatibility with metadata."""

    if not hasattr(loaded_model, "predict_proba"):
        raise ValueError("Model must implement predict_proba().")

    expected_features = getattr(loaded_model, "n_features_in_", None)
    if expected_features is not None and expected_features != len(columns):
        raise ValueError(
            f"Model expects {expected_features} features, "
            f"but metadata contains {len(columns)}."
        )

    model_feature_names = getattr(loaded_model, "feature_names_in_", None)
    if model_feature_names is not None and list(model_feature_names) != columns:
        raise ValueError("Model feature names do not match metadata.")

    classes = getattr(loaded_model, "classes_", None)
    if classes is None:
        raise ValueError("Model does not expose classes_.")

    if 1 not in list(classes):
        raise ValueError(f"Positive class 1 not found. Classes: {classes}")


# ============================================================
# 8. MODEL LOADING
# ============================================================


def load_model_artifacts() -> None:
    """
    Load model and metadata.

    Application state is updated only after successful validation.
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

    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    validate_metadata(metadata)

    model_path = resolve_model_path(metadata)
    if not model_path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")

    logger.info("Loading model: %s", model_path)
    loaded_model = joblib.load(model_path)

    columns = metadata["feature_columns"]
    validate_loaded_model(loaded_model, columns)

    resolved_model_name = _infer_model_name(metadata, loaded_model, model_path)

    new_info = {
        "model_name": resolved_model_name,
        "model_version": metadata.get("model_version", "1.0.0"),
        "roc_auc": metadata.get("oof_roc_auc", metadata.get("model_roc_auc")),
        "ks_statistic": metadata.get("oof_ks", metadata.get("model_ks")),
        "n_features": len(columns),
        "model_file": model_path.name,
        "metadata_version": metadata.get("metadata_version", "legacy"),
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
# 9. APPLICATION LIFECYCLE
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


class _ServiceMetrics:
    """Thread-safe in-memory operational telemetry for the serving API."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.started_at = time.monotonic()
        self.requests_total = 0
        self.predictions_total = 0
        self.errors_total = 0
        self.decisions = {"APPROVE": 0, "REJECT": 0}
        self.risk_bands = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "VERY_HIGH": 0}
        self.latencies_ms: deque[float] = deque(maxlen=1000)

    def record_request(self, latency_ms: float, status_code: int) -> None:
        with self._lock:
            self.requests_total += 1
            self.latencies_ms.append(latency_ms)
            if status_code >= 500:
                self.errors_total += 1

    def record_prediction(self, decision: str, risk_band: str) -> None:
        with self._lock:
            self.predictions_total += 1
            if decision in self.decisions:
                self.decisions[decision] += 1
            if risk_band in self.risk_bands:
                self.risk_bands[risk_band] += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            samples = list(self.latencies_ms)
            avg_latency = float(np.mean(samples)) if samples else 0.0
            p95_latency = float(np.percentile(samples, 95)) if samples else 0.0
            return {
                "uptime_seconds": round(time.monotonic() - self.started_at, 2),
                "requests_total": self.requests_total,
                "predictions_total": self.predictions_total,
                "errors_total": self.errors_total,
                "decisions": dict(self.decisions),
                "risk_bands": dict(self.risk_bands),
                "avg_latency_ms": round(avg_latency, 3),
                "p95_latency_ms": round(p95_latency, 3),
            }


service_metrics = _ServiceMetrics()
    logger.info("API shutdown completed.")


# ============================================================
# 10. FASTAPI APPLICATION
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


@app.middleware("http")
async def add_observability_headers(request: Request, call_next):
    """Attach request ID, latency header, and update service telemetry."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    service_metrics.record_request(elapsed_ms, response.status_code)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


# ============================================================
# 11. REQUEST SCHEMAS
# ============================================================


class ApplicantData(BaseModel):
    """
    Simplified applicant information.

    Historical bureau, previous application, and repayment
    features unavailable through this schema use training-derived defaults.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    age_years: float = Field(..., ge=18, le=100)
    gender: str = Field(..., description="Gender: M or F.")

    amt_income_total: float = Field(..., gt=0)
    amt_credit: float = Field(..., gt=0)
    amt_annuity: float = Field(..., gt=0)
    amt_goods_price: float = Field(..., gt=0)

    ext_source_1: float = Field(0.5, ge=0, le=1)
    ext_source_2: float = Field(0.5, ge=0, le=1)
    ext_source_3: float = Field(0.5, ge=0, le=1)

    employed_years: float = Field(0, ge=0, le=60)
    cnt_fam_members: float = Field(1, ge=1, le=20)
    cnt_children: float = Field(0, ge=0, le=20)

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

    @model_validator(mode="after")
    def validate_applicant(self) -> ApplicantData:
        if self.employed_years > self.age_years:
            raise ValueError("Employment years cannot exceed applicant age.")
        if self.cnt_children > self.cnt_fam_members:
            raise ValueError("Number of children cannot exceed family members.")
        if self.amt_annuity > self.amt_income_total * 12:
            raise ValueError(
                "Annual loan annuity appears inconsistent with annual income."
            )
        return self


class PredictionRequest(BaseModel):
    """
    Complete engineered feature vector.

    The caller must provide every feature expected by the trained model.
    """

    model_config = ConfigDict(extra="forbid")

    features: dict[str, Any] = Field(
        ...,
        description="Dictionary containing all engineered model features.",
    )


# ============================================================
# 12. RESPONSE SCHEMA
# ============================================================


class PredictionResponse(BaseModel):

    model_config = ConfigDict(protected_namespaces=())

    probability_default: float
    probability_repaid: float
    decision: str
    risk_band: str
    model_name: str
    model_version: str
    timestamp: str
    notice: str


class BatchApplicantRequest(BaseModel):
    """Batch prediction request for multiple simplified applicant profiles."""

    model_config = ConfigDict(extra="forbid")

    applicants: list[ApplicantData] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"List of 1 to {MAX_BATCH_SIZE} applicant records.",
    )


class BatchPredictionResponse(BaseModel):
    """Aggregated response for batch applicant scoring."""

    model_config = ConfigDict(protected_namespaces=())

    count: int
    approved_count: int
    rejected_count: int
    predictions: list[PredictionResponse]


# ============================================================
# 13. FEATURE PREPARATION
# ============================================================


def _validate_and_order_features(features: pd.DataFrame) -> pd.DataFrame:
    """Validate categorical reconstruction, numeric finiteness, and column order."""

    for column in categorical_columns:
        vocabulary = category_vocabularies[column]
        features[column] = pd.Categorical(
            features[column],
            categories=vocabulary,
        )

    numeric_columns = [
        column for column in feature_columns if column not in categorical_columns
    ]

    for column in numeric_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    features[numeric_columns] = features[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if features[numeric_columns].isnull().any().any():
        raise ValueError("Prepared numeric features contain missing values.")

    numeric_values = features[numeric_columns].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric_values).all():
        raise ValueError("Prepared features contain non-finite values.")

    features = features[feature_columns]

    if features.shape[1] != len(feature_columns):
        raise ValueError("Feature count does not match model metadata.")

    if list(features.columns) != feature_columns:
        raise ValueError("Feature ordering does not match model metadata.")

    return features


def prepare_features(
    data: ApplicantData,
) -> pd.DataFrame:
    """
    Prepare model features from simplified applicant data using training metadata.

    Matches application_features.py formulas and fills unavailable
    historical features with training-derived defaults.
    """

    if not feature_columns:
        raise RuntimeError("Feature metadata is not initialized.")

    row = dict(feature_defaults)

    income = data.amt_income_total
    credit = data.amt_credit
    annuity = data.amt_annuity
    goods = data.amt_goods_price
    family = data.cnt_fam_members
    children = data.cnt_children
    age = data.age_years
    employed = data.employed_years

    direct_features: dict[str, Any] = {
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

    if "CODE_GENDER" in feature_columns:
        if "CODE_GENDER" in categorical_columns:
            direct_features["CODE_GENDER"] = data.gender
        else:
            direct_features["CODE_GENDER"] = {"F": 0, "M": 1}[data.gender]

    scores = np.array(
        [data.ext_source_1, data.ext_source_2, data.ext_source_3],
        dtype=np.float64,
    )

    derived_features: dict[str, Any] = {
        "CREDIT_INCOME_RATIO": safe_divide(credit, income),
        "ANNUITY_INCOME_RATIO": safe_divide(annuity, income),
        "CREDIT_TERM": safe_divide(credit, annuity),
        "CREDIT_GOODS_RATIO": safe_divide(credit, goods),
        "INCOME_PER_PERSON": safe_divide(income, family),
        "INCOME_PER_CHILD": safe_divide(income, children),
        "ANNUITY_CREDIT_RATIO": safe_divide(annuity, credit),
        "DOWN_PAYMENT_RATIO": safe_divide(goods - credit, goods),
        "INCOME_PER_FAMILY_MEMBER": safe_divide(income, family),
        "EMPLOYMENT_RATIO": safe_divide(employed, age),
        "START_WORK_AGE": age - employed,
        "RETIREMENT_AGE_REMAINING": max(65 - age, 0.0),
        "EMPLOYMENT_STABILITY": safe_divide(employed, age - 18),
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

    for column, value in {**direct_features, **derived_features}.items():
        if column in feature_columns:
            row[column] = get_feature_value(column, value)

    for column in categorical_columns:
        vocabulary = category_vocabularies[column]
        value = row.get(column)
        if pd.isna(value) or value not in vocabulary:
            if missing_category_token in vocabulary:
                row[column] = missing_category_token
            else:
                row[column] = feature_defaults[column]

    features = pd.DataFrame([row], columns=feature_columns)
    return _validate_and_order_features(features)


def prepare_feature_vector(
    input_features: dict[str, Any],
) -> pd.DataFrame:
    """
    Validate and prepare a complete engineered feature vector.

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
        raise ValueError(f"Missing required features: {sorted(missing)[:30]}")

    if unexpected:
        raise ValueError(f"Unexpected features supplied: {sorted(unexpected)[:30]}")

    row: dict[str, Any] = {}
    categorical_set = set(categorical_columns)

    for column in feature_columns:
        value = input_features[column]

        if value is None:
            raise ValueError(f"Feature '{column}' cannot be null.")

        if column in categorical_set:
            if not isinstance(value, str):
                raise ValueError(f"Categorical feature '{column}' must be a string.")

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

    features = pd.DataFrame([row], columns=feature_columns)
    return _validate_and_order_features(features)


# ============================================================
# 14. MODEL PREDICTION
# ============================================================


def predict_default_probability(
    features: pd.DataFrame,
) -> float:
    """Return probability corresponding to positive class 1."""

    if model is None:
        raise RuntimeError("Model is not initialized.")

    if model_info is None:
        raise RuntimeError("Model information is unavailable.")

    prediction_features = features.copy()
    model_name = str(model_info.get("model_name", "")).lower()

    # CatBoost expects categorical values as non-null strings.
    if "catboost" in model_name:
        for column in categorical_columns:
            if column in prediction_features.columns:
                prediction_features[column] = (
                    prediction_features[column]
                    .astype("object")
                    .fillna(missing_category_token)
                    .astype(str)
                )

    probabilities = np.asarray(
        model.predict_proba(prediction_features),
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
# 15. RISK CLASSIFICATION
# ============================================================


def classify_risk(
    probability: float,
) -> str:
    """Classify predicted default probability into a risk band."""

    if isinstance(probability, bool) or not isinstance(
        probability, (int, float, np.number)
    ):
        raise ValueError("Probability must be numeric.")

    probability_value = float(probability)
    if not np.isfinite(probability_value) or not 0 <= probability_value <= 1:
        raise ValueError("Probability must be between 0 and 1.")

    if probability_value < 0.10:
        return "LOW"

    if probability_value < 0.25:
        return "MEDIUM"

    if probability_value < 0.50:
        return "HIGH"

    return "VERY_HIGH"


def _build_prediction_response(
    features: pd.DataFrame,
    notice: str,
) -> PredictionResponse:
    """Run inference and assemble a standardized prediction response."""

    probability_default = predict_default_probability(features)
    probability_repaid = 1.0 - probability_default
    risk_band = classify_risk(probability_default)
    decision = "APPROVE" if probability_default < MODEL_THRESHOLD else "REJECT"
    timestamp = datetime.now(timezone.utc).isoformat()

    service_metrics.record_prediction(decision=decision, risk_band=risk_band)

    logger.info(
        "Prediction generated | Default Probability=%.4f | Risk=%s | Decision=%s",
        probability_default,
        risk_band,
        decision,
    )

    return PredictionResponse(
        probability_default=round(probability_default, 4),
        probability_repaid=round(probability_repaid, 4),
        decision=decision,
        risk_band=risk_band,
        model_name=str(model_info["model_name"]),
        model_version=str(model_info["model_version"]),
        timestamp=timestamp,
        notice=notice,
    )


def _ensure_service_ready() -> None:
    if not model_ready or model_info is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction service is not ready.",
        )


# ============================================================
# 16. ENDPOINTS
# ============================================================


@app.get("/")
def root():
    return {
        "service": "Credit Risk Prediction API",
        "status": "running",
        "version": API_VERSION,
        "model": model_info["model_name"] if model_info else None,
        "documentation": "/docs",
        "health": "/health",
        "readiness": "/ready",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "credit-risk-api",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/ready")
def readiness():
    if not model_ready or model is None or model_info is None:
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


@app.get("/metrics")
def metrics():
    """Return operational service metrics and latency percentiles."""
    return {
        "service": "credit-risk-api",
        "model_ready": model_ready,
        "api_version": API_VERSION,
        **service_metrics.snapshot(),
    }


@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(data: ApplicantData):
    """Predict loan default probability from simplified applicant details."""

    _ensure_service_ready()

    try:
        features = prepare_features(data)
        return _build_prediction_response(
            features,
            notice=(
                "This prediction uses a simplified applicant profile. "
                "Historical bureau, previous-loan and repayment features "
                "use training-derived defaults. The prediction should "
                "not be used as the sole basis for a real lending decision."
            ),
        )
    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Invalid prediction request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(request: BatchApplicantRequest):
    """Score a batch of simplified applicant profiles."""

    _ensure_service_ready()

    notice = (
        "This prediction uses a simplified applicant profile. "
        "Historical bureau, previous-loan and repayment features "
        "use training-derived defaults. The prediction should "
        "not be used as the sole basis for a real lending decision."
    )

    try:
        results = [
            _build_prediction_response(prepare_features(applicant), notice=notice)
            for applicant in request.applicants
        ]
        approved = sum(1 for item in results if item.decision == "APPROVE")
        return BatchPredictionResponse(
            count=len(results),
            approved_count=approved,
            rejected_count=len(results) - approved,
            predictions=results,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Invalid batch prediction request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Batch prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed due to an internal error.",
        ) from exc


@app.post(
    "/predict/features",
    response_model=PredictionResponse,
)
def predict_from_features(request: PredictionRequest):
    """Predict loan default probability from a complete engineered feature vector."""

    _ensure_service_ready()

    try:
        features = prepare_feature_vector(request.features)
        return _build_prediction_response(
            features,
            notice=(
                "This is a machine learning risk estimate, not a lending "
                "decision. The output should not be used as the sole "
                "basis for approving or rejecting a loan."
            ),
        )
    except HTTPException:
        raise
    except ValueError as exc:
        logger.warning("Invalid feature-vector prediction request: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Feature-vector prediction failed.")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error.",
        ) from exc


# ============================================================
# 17. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.serving.app:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
