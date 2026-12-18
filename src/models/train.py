"""
Multi-model training pipeline for Credit Risk MLOps.

Models:
    1. LightGBM
    2. XGBoost
    3. CatBoost

Features:
    - Stratified K-Fold cross-validation
    - Consistent categorical preprocessing
    - Out-of-fold predictions
    - MLflow experiment tracking
    - Model evaluation and comparison
    - Best-fold model persistence
    - Feature metadata persistence
    - Training reports

Note:
    The saved model is the best-performing CV fold model.
    It is not a final model retrained on the complete dataset.
"""

from __future__ import annotations

import json
import logging
import time
import warnings

from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import mlflow.catboost

import numpy as np
import pandas as pd

import lightgbm as lgb
import xgboost as xgb

from catboost import CatBoostClassifier

from sklearn.model_selection import StratifiedKFold

from src.models.utils import (
    evaluate_model,
    print_metrics,
    compare_metrics,
)

# =========================================================
# LOGGING
# =========================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "train_features.parquet"

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"

OOF_DIR = REPORTS_DIR / "oof"

MLFLOW_TRACKING_DIR = PROJECT_ROOT / "mlruns"

TARGET_COLUMN = "TARGET"

ID_COLUMN = "SK_ID_CURR"

DEFAULT_SEED = 42

DEFAULT_N_FOLDS = 5

MLFLOW_EXPERIMENT = "credit-risk-default"

MISSING_CATEGORY = "__MISSING__"

EARLY_STOPPING_ROUNDS = 50


# =========================================================
# DIRECTORY MANAGEMENT
# =========================================================


def ensure_directories() -> None:
    """Create required output directories."""

    directories = [
        MODELS_DIR,
        REPORTS_DIR,
        OOF_DIR,
        MLFLOW_TRACKING_DIR,
    ]

    for directory in directories:

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# =========================================================
# SERIALIZATION
# =========================================================


def make_json_serializable(
    value: Any,
) -> Any:
    """Convert NumPy and other objects into JSON-compatible values."""

    if isinstance(value, dict):

        return {str(key): make_json_serializable(val) for key, val in value.items()}

    if isinstance(value, (list, tuple)):

        return [make_json_serializable(item) for item in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):

        if not np.isfinite(value):
            return None

        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, float):

        if not np.isfinite(value):
            return None

        return value

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if value is pd.NA:
        return None

    return value


def save_json(
    data: dict | list,
    path: Path,
) -> None:
    """Save JSON using a temporary file to avoid partial writes."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:

        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                make_json_serializable(data),
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        temporary_path.replace(path)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


# =========================================================
# MLFLOW
# =========================================================


def setup_mlflow(
    experiment_name: str = MLFLOW_EXPERIMENT,
) -> None:
    """Configure local MLflow tracking."""

    MLFLOW_TRACKING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_DIR.resolve().as_uri())

    mlflow.set_experiment(experiment_name)


def log_available_metrics(
    metrics: dict[str, Any],
    prefix: str = "",
) -> None:
    """Log valid numerical metrics to MLflow."""

    for metric_name, value in metrics.items():

        if isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):

            numeric_value = float(value)

            if np.isfinite(numeric_value):

                mlflow.log_metric(
                    f"{prefix}{metric_name}",
                    numeric_value,
                )


def log_parameters(
    parameters: dict[str, Any],
) -> None:
    """Log model parameters to MLflow."""

    for key, value in parameters.items():

        if value is None:
            continue

        if isinstance(value, (dict, list, tuple)):
            value = json.dumps(make_json_serializable(value))

        mlflow.log_param(
            str(key),
            str(value),
        )


# =========================================================
# DATA LOADING
# =========================================================


def load_features(
    path: str | Path = FEATURES_PATH,
) -> pd.DataFrame:
    """Load engineered training features."""

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if not path.exists():

        raise FileNotFoundError(f"Training feature file not found: {path}")

    if not path.is_file():

        raise ValueError(f"Expected a feature file, received: {path}")

    logger.info(
        "Loading features from %s",
        path,
    )

    df = pd.read_parquet(path)

    if df.empty:

        raise ValueError("Training dataset is empty.")

    logger.info(
        "Dataset shape: %s",
        df.shape,
    )

    return df


# =========================================================
# DATA VALIDATION
# =========================================================


def validate_dataset(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> None:
    """Validate the training dataset."""

    if not isinstance(df, pd.DataFrame):

        raise TypeError("Expected a pandas DataFrame.")

    if df.empty:

        raise ValueError("Dataset cannot be empty.")

    if df.columns.duplicated().any():

        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate columns detected: {duplicates}")

    if target_col not in df.columns:

        raise ValueError(f"Target column '{target_col}' is missing.")

    if df[target_col].isna().any():

        raise ValueError("Target column contains missing values.")

    target = pd.to_numeric(
        df[target_col],
        errors="coerce",
    )

    if target.isna().any():

        raise ValueError("Target column contains non-numeric values.")

    if not target.isin([0, 1]).all():

        raise ValueError("Target must contain only binary labels 0 and 1.")

    if target.nunique() != 2:

        raise ValueError("Both target classes must be present.")

    if ID_COLUMN in df.columns:

        if df[ID_COLUMN].isna().any():

            raise ValueError(f"{ID_COLUMN} contains missing values.")

        if df[ID_COLUMN].duplicated().any():

            raise ValueError(f"Duplicate applicant IDs found in {ID_COLUMN}.")

    logger.info(
        "Dataset validation successful. Positive rate: %.4f",
        target.mean(),
    )


# =========================================================
# CATEGORICAL FEATURE HANDLING
# =========================================================


def get_categorical_columns(
    X: pd.DataFrame,
) -> list[str]:
    """Identify categorical and string columns."""

    return X.select_dtypes(
        include=[
            "object",
            "category",
            "string",
        ]
    ).columns.tolist()


def normalize_categorical_features(
    X: pd.DataFrame,
    categories: dict[str, list[str]] | None = None,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """
    Convert categorical features into pandas categorical dtype.

    Maintains a consistent category vocabulary.

    Missing and unseen values are mapped to MISSING_CATEGORY.
    """

    if not isinstance(X, pd.DataFrame):

        raise TypeError("X must be a pandas DataFrame.")

    X = X.copy()

    categorical_columns = get_categorical_columns(X)

    if categories is None:

        categories = {}

        for column in categorical_columns:

            values = X[column].astype("string").fillna(MISSING_CATEGORY).astype(str)

            categories[column] = sorted(
                set(values.unique().tolist()) | {MISSING_CATEGORY}
            )

    for column in categorical_columns:

        if column not in categories:

            raise ValueError(f"Category vocabulary missing for '{column}'.")

        vocabulary = list(
            dict.fromkeys(
                [str(value) for value in categories[column]] + [MISSING_CATEGORY]
            )
        )

        values = X[column].astype("string").fillna(MISSING_CATEGORY).astype(str)

        unknown_values = set(values.unique()) - set(vocabulary)

        if unknown_values:

            logger.warning(
                "Unknown categories in %s: %s. "
                "Mapping them to the missing category.",
                column,
                list(unknown_values)[:10],
            )

            values = values.where(
                values.isin(vocabulary),
                MISSING_CATEGORY,
            )

        X[column] = pd.Categorical(
            values,
            categories=vocabulary,
        )

        categories[column] = vocabulary

    return X, categories


def get_feature_defaults(
    X: pd.DataFrame,
    categorical_columns: list[str],
) -> dict[str, Any]:
    """
    Generate default values for serving.

    Numeric features:
        Median value.

    Categorical features:
        Most frequent category.
    """

    defaults = {}

    for column in X.columns:

        if column in categorical_columns:

            values = X[column].astype("string").dropna()

            if values.empty:

                defaults[column] = MISSING_CATEGORY

            else:

                mode = values.mode()

                defaults[column] = (
                    str(mode.iloc[0]) if not mode.empty else MISSING_CATEGORY
                )

        else:

            values = pd.to_numeric(
                X[column],
                errors="coerce",
            )

            median = values.median()

            defaults[column] = float(median) if pd.notna(median) else 0.0

    return defaults


# =========================================================
# FEATURE VALIDATION
# =========================================================


def validate_features(
    X: pd.DataFrame,
) -> None:
    """Validate the model feature matrix."""

    if not isinstance(X, pd.DataFrame):

        raise TypeError("Feature matrix must be a pandas DataFrame.")

    if X.empty:

        raise ValueError("Feature matrix is empty.")

    if X.columns.duplicated().any():

        raise ValueError("Duplicate feature names detected.")

    if not all(isinstance(column, str) for column in X.columns):

        raise ValueError("All feature names must be strings.")

    if X.isna().all().any():

        empty_columns = X.columns[X.isna().all()].tolist()

        raise ValueError(f"Entirely missing features: {empty_columns}")

    numeric_columns = X.select_dtypes(include=[np.number]).columns

    if len(numeric_columns):

        numeric_values = X[numeric_columns].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

        if np.isinf(numeric_values).any():

            raise ValueError("Feature matrix contains infinite values.")

    unsupported_columns = []

    for column in X.columns:

        dtype = X[column].dtype

        if pd.api.types.is_datetime64_any_dtype(
            dtype
        ) or pd.api.types.is_timedelta64_dtype(dtype):

            unsupported_columns.append(column)

    if unsupported_columns:

        raise ValueError(
            "Datetime and timedelta features must be "
            f"engineered before training: {unsupported_columns}"
        )


# =========================================================
# DATA PREPARATION
# =========================================================


def prepare_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Separate features and target.

    Removes:
        - Target column
        - Applicant ID

    Normalizes categorical features.
    """

    validate_dataset(
        df,
        target_col,
    )

    drop_columns = [target_col]

    if ID_COLUMN in df.columns:
        drop_columns.append(ID_COLUMN)

    X = df.drop(columns=drop_columns).copy()

    y = pd.to_numeric(
        df[target_col],
        errors="raise",
    ).to_numpy(dtype=np.int32)

    if X.empty:

        raise ValueError("No features available for training.")

    X, _ = normalize_categorical_features(X)

    validate_features(X)

    logger.info(
        "Feature matrix shape: %s",
        X.shape,
    )

    logger.info(
        "Categorical feature count: %d",
        len(get_categorical_columns(X)),
    )

    logger.info(
        "Target distribution: %s",
        pd.Series(y).value_counts(normalize=True).to_dict(),
    )

    return X, y


# =========================================================
# MODEL PARAMETERS
# =========================================================


def get_lgbm_params(
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """LightGBM configuration."""

    return {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": -1,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "reg_alpha": 0.1,
        "reg_lambda": 0.1,
        "n_estimators": 1000,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "is_unbalance": True,
    }


def get_xgb_params(
    y: np.ndarray | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    XGBoost configuration.

    scale_pos_weight is calculated using the training
    fold's class distribution.
    """

    scale_pos_weight = 3.0

    if y is not None:

        class_counts = np.bincount(
            np.asarray(y, dtype=np.int32),
            minlength=2,
        )

        if class_counts[1] == 0:

            raise ValueError("XGBoost training data contains no positive samples.")

        scale_pos_weight = float(class_counts[0] / class_counts[1])

    return {
        "objective": "binary:logistic",
        "eval_metric": "auc",
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "n_estimators": 1000,
        "random_state": seed,
        "n_jobs": -1,
        "scale_pos_weight": scale_pos_weight,
        "tree_method": "hist",
        "enable_categorical": True,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    }


def get_catboost_params(
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """CatBoost configuration."""

    return {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "random_seed": seed,
        "eval_metric": "AUC",
        "loss_function": "Logloss",
        "verbose": False,
        "auto_class_weights": "Balanced",
        "thread_count": -1,
        "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    }


# =========================================================
# MODEL TRAINERS
# =========================================================


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = DEFAULT_SEED,
):
    """Train LightGBM with early stopping."""

    model = lgb.LGBMClassifier(**get_lgbm_params(seed))

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=EARLY_STOPPING_ROUNDS,
                verbose=False,
            ),
            lgb.log_evaluation(period=200),
        ],
    )

    return model


def train_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = DEFAULT_SEED,
):
    """Train XGBoost with native categorical support."""

    model = xgb.XGBClassifier(
        **get_xgb_params(
            y_train,
            seed,
        )
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    return model


def prepare_catboost_data(
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """Convert categorical features into strings for CatBoost."""

    X_cb = X.copy()

    categorical_columns = get_categorical_columns(X_cb)

    for column in categorical_columns:

        X_cb[column] = (
            X_cb[column]
            .astype("object")
            .where(
                X_cb[column].notna(),
                MISSING_CATEGORY,
            )
            .astype(str)
        )

    return (
        X_cb,
        categorical_columns,
    )


def train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = DEFAULT_SEED,
):
    """Train CatBoost with categorical feature support."""

    X_train_cb, categorical_columns = prepare_catboost_data(X_train)

    X_val_cb, _ = prepare_catboost_data(X_val)

    model = CatBoostClassifier(**get_catboost_params(seed))

    model.fit(
        X_train_cb,
        y_train,
        eval_set=(
            X_val_cb,
            y_val,
        ),
        cat_features=categorical_columns,
        use_best_model=True,
    )

    return model


MODEL_TRAINERS = {
    "LightGBM": train_lgbm,
    "XGBoost": train_xgb,
    "CatBoost": train_catboost,
}


# =========================================================
# PREDICTION
# =========================================================


def get_positive_class_probabilities(
    model,
    X: pd.DataFrame,
) -> np.ndarray:
    """Extract probabilities for positive class 1."""

    probabilities = np.asarray(model.predict_proba(X))

    classes = np.asarray(model.classes_)

    positive_indices = np.where(classes == 1)[0]

    if len(positive_indices) != 1:

        raise ValueError("Model does not contain exactly one positive class.")

    if probabilities.ndim != 2:

        raise ValueError("Model predict_proba must return a two-dimensional array.")

    predictions = probabilities[
        :,
        int(positive_indices[0]),
    ]

    if not np.all(np.isfinite(predictions)):

        raise ValueError("Invalid prediction probabilities generated.")

    if np.any((predictions < 0) | (predictions > 1)):

        raise ValueError("Prediction probabilities must be between 0 and 1.")

    return predictions.astype(np.float64)


def predict_model(
    model,
    X: pd.DataFrame,
    model_name: str,
) -> np.ndarray:
    """Generate positive-class probabilities."""

    if model_name not in MODEL_TRAINERS:

        raise ValueError(f"Unsupported model: {model_name}")

    if model_name == "CatBoost":

        X_pred, _ = prepare_catboost_data(X)

    else:

        X_pred = X

    return get_positive_class_probabilities(
        model,
        X_pred,
    )


# =========================================================
# FEATURE METADATA
# =========================================================


def build_feature_metadata(
    X: pd.DataFrame,
    categories: dict[str, list[str]],
    model_name: str,
    seed: int,
) -> dict[str, Any]:
    """
    Build serving metadata.

    Includes:
        - Feature order
        - Categorical columns
        - Category vocabularies
        - Default values
        - Training information
    """

    categorical_columns = get_categorical_columns(X)

    defaults = get_feature_defaults(
        X,
        categorical_columns,
    )

    return {
        "metadata_version": "2.1",
        "model_name": model_name,
        "feature_columns": X.columns.tolist(),
        "categorical_columns": categorical_columns,
        "category_vocabularies": categories,
        "feature_defaults": defaults,
        "n_features": int(X.shape[1]),
        "n_training_samples": int(X.shape[0]),
        "random_seed": int(seed),
        "missing_category_token": MISSING_CATEGORY,
    }


# =========================================================
# CROSS-VALIDATION VALIDATION
# =========================================================


def validate_training_inputs(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    applicant_ids: np.ndarray | None,
    n_folds: int,
) -> np.ndarray:
    """Validate inputs before starting cross-validation."""

    if model_name not in MODEL_TRAINERS:

        raise ValueError(f"Unsupported model: {model_name}")

    if not isinstance(X, pd.DataFrame):

        raise TypeError("X must be a pandas DataFrame.")

    if not isinstance(n_folds, (int, np.integer)):

        raise TypeError("n_folds must be an integer.")

    if n_folds < 2:

        raise ValueError("n_folds must be at least 2.")

    if X.empty:

        raise ValueError("Feature matrix cannot be empty.")

    y = np.asarray(y)

    if y.ndim != 1:

        raise ValueError("Target must be a one-dimensional array.")

    if len(X) != len(y):

        raise ValueError("Feature and target length mismatch.")

    if pd.isna(y).any():

        raise ValueError("Target contains missing values.")

    if not np.isin(
        y,
        [0, 1],
    ).all():

        raise ValueError("Target must contain only binary values 0 and 1.")

    y = y.astype(np.int32)

    class_counts = np.bincount(
        y,
        minlength=2,
    )

    if np.min(class_counts) < n_folds:

        raise ValueError(
            "Each target class must contain at least "
            f"{n_folds} samples. "
            f"Found: {class_counts.tolist()}"
        )

    if applicant_ids is not None:

        applicant_ids = np.asarray(applicant_ids)

        if applicant_ids.ndim != 1:

            raise ValueError("Applicant IDs must be one-dimensional.")

        if len(applicant_ids) != len(y):

            raise ValueError("Applicant ID length mismatch.")

        if pd.isna(applicant_ids).any():

            raise ValueError("Applicant IDs contain missing values.")

        if pd.Series(applicant_ids).duplicated().any():

            raise ValueError("Applicant IDs contain duplicates.")

    validate_features(X)

    return y


# =========================================================
# MODEL ARTIFACT PERSISTENCE
# =========================================================


def save_model_artifact(
    model,
    path: Path,
) -> None:
    """Save model using an atomic temporary file."""

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(f"{path.stem}.tmp{path.suffix}")

    try:

        joblib.dump(
            model,
            temporary_path,
            compress=3,
        )

        temporary_path.replace(path)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


def save_oof_predictions(
    y: np.ndarray,
    predictions: np.ndarray,
    applicant_ids: np.ndarray | None,
    path: Path,
) -> None:
    """Save out-of-fold predictions to Parquet."""

    if len(y) != len(predictions):

        raise ValueError("OOF target and prediction lengths do not match.")

    data = {
        "y_true": y,
        "y_pred": predictions,
    }

    oof_data = pd.DataFrame(data)

    if applicant_ids is not None:

        oof_data.insert(
            0,
            ID_COLUMN,
            applicant_ids,
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(f"{path.stem}.tmp{path.suffix}")

    try:

        oof_data.to_parquet(
            temporary_path,
            index=False,
        )

        # Verify the saved file.
        verification = pd.read_parquet(temporary_path)

        if len(verification) != len(oof_data):

            raise RuntimeError("OOF artifact verification failed.")

        temporary_path.replace(path)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


# =========================================================
# CROSS-VALIDATION TRAINING
# =========================================================


def train_model_cv(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    applicant_ids: np.ndarray | None = None,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
    mlflow_exp: str = MLFLOW_EXPERIMENT,
) -> dict[str, Any]:
    """
    Train a model using Stratified K-Fold CV.

    Saves:
        - OOF predictions
        - Fold metrics
        - Best fold model
        - Feature metadata
        - MLflow artifacts
    """

    y = validate_training_inputs(
        model_name=model_name,
        X=X,
        y=y,
        applicant_ids=applicant_ids,
        n_folds=n_folds,
    )

    # -----------------------------------------------------
    # Consistent categorical vocabulary
    # -----------------------------------------------------

    X, categories = normalize_categorical_features(X)

    validate_features(X)

    ensure_directories()

    logger.info(
        "Starting %s with %d-fold CV.",
        model_name,
        n_folds,
    )

    setup_mlflow(mlflow_exp)

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    oof_predictions = np.full(
        len(X),
        np.nan,
        dtype=np.float64,
    )

    prediction_assigned = np.zeros(
        len(X),
        dtype=bool,
    )

    fold_metrics = []

    fold_models = []

    training_start = time.time()

    # -----------------------------------------------------
    # MLflow experiment
    # -----------------------------------------------------

    with mlflow.start_run(run_name=model_name) as run:

        # -------------------------------------------------
        # Log parameters
        # -------------------------------------------------

        parameters = {
            "model_type": model_name,
            "n_folds": n_folds,
            "n_features": X.shape[1],
            "n_samples": X.shape[0],
            "random_seed": seed,
            "categorical_features": len(get_categorical_columns(X)),
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
        }

        if model_name == "LightGBM":

            parameters.update(get_lgbm_params(seed))

        elif model_name == "XGBoost":

            parameters.update(get_xgb_params(y, seed))

        elif model_name == "CatBoost":

            parameters.update(get_catboost_params(seed))

        log_parameters(parameters)

        # -------------------------------------------------
        # Cross-validation
        # -------------------------------------------------

        for fold, (train_idx, val_idx) in enumerate(
            skf.split(X, y),
            start=1,
        ):

            logger.info(
                "%s | Fold %d/%d",
                model_name,
                fold,
                n_folds,
            )

            X_train = X.iloc[train_idx].copy()

            X_val = X.iloc[val_idx].copy()

            y_train = y[train_idx]

            y_val = y[val_idx]

            # Train model.
            model = MODEL_TRAINERS[model_name](
                X_train,
                y_train,
                X_val,
                y_val,
                seed,
            )

            # Predict validation probabilities.
            val_predictions = predict_model(
                model,
                X_val,
                model_name,
            )

            if len(val_predictions) != len(val_idx):

                raise RuntimeError(f"Fold {fold} prediction length mismatch.")

            if not np.all(np.isfinite(val_predictions)):

                raise RuntimeError(f"Invalid predictions in fold {fold}.")

            if prediction_assigned[val_idx].any():

                raise RuntimeError(f"Duplicate OOF assignment in fold {fold}.")

            oof_predictions[val_idx] = val_predictions

            prediction_assigned[val_idx] = True

            # Evaluate fold.
            metrics = evaluate_model(
                y_val,
                val_predictions,
            )

            if metrics["roc_auc"] is None:

                raise RuntimeError(f"ROC-AUC unavailable in fold {fold}.")

            fold_metrics.append(metrics)

            fold_models.append(model)

            # Store fold information.
            model._cv_fold = fold

            model._cv_roc_auc = float(metrics["roc_auc"])

            print_metrics(
                metrics,
                model_name=f"{model_name} - Fold {fold}",
            )

            log_available_metrics(
                metrics,
                prefix=f"fold_{fold}_",
            )

            logger.info(
                "%s Fold %d | ROC-AUC: %.6f | KS: %s",
                model_name,
                fold,
                metrics["roc_auc"],
                metrics["ks"],
            )

        # -------------------------------------------------
        # Validate OOF predictions
        # -------------------------------------------------

        if not prediction_assigned.all():

            raise RuntimeError("Some observations did not receive OOF predictions.")

        if not np.all(np.isfinite(oof_predictions)):

            raise RuntimeError("OOF predictions contain invalid values.")

        if np.any((oof_predictions < 0) | (oof_predictions > 1)):

            raise RuntimeError("OOF predictions contain probabilities outside [0, 1].")

        # -------------------------------------------------
        # Overall OOF evaluation
        # -------------------------------------------------

        oof_metrics = evaluate_model(
            y,
            oof_predictions,
        )

        print_metrics(
            oof_metrics,
            model_name=f"{model_name} - Overall OOF",
        )

        log_available_metrics(
            oof_metrics,
            prefix="oof_",
        )

        # -------------------------------------------------
        # CV summary
        # -------------------------------------------------

        fold_auc_scores = [metrics["roc_auc"] for metrics in fold_metrics]

        cv_mean_auc = float(np.mean(fold_auc_scores))

        cv_std_auc = float(np.std(fold_auc_scores))

        oof_metrics["cv_mean_roc_auc"] = cv_mean_auc

        oof_metrics["cv_std_roc_auc"] = cv_std_auc

        oof_metrics["cv_n_folds"] = n_folds

        oof_metrics["cv_seed"] = seed

        mlflow.log_metric(
            "cv_mean_roc_auc",
            cv_mean_auc,
        )

        mlflow.log_metric(
            "cv_std_roc_auc",
            cv_std_auc,
        )

        # -------------------------------------------------
        # Training time
        # -------------------------------------------------

        training_time_seconds = time.time() - training_start

        training_time_minutes = training_time_seconds / 60

        mlflow.log_metric(
            "training_time_minutes",
            float(training_time_minutes),
        )

        # -------------------------------------------------
        # Save OOF predictions
        # -------------------------------------------------

        oof_path = OOF_DIR / f"{model_name.lower()}_oof.parquet"

        save_oof_predictions(
            y=y,
            predictions=oof_predictions,
            applicant_ids=applicant_ids,
            path=oof_path,
        )

        mlflow.log_artifact(
            str(oof_path),
            artifact_path="oof_predictions",
        )

        # -------------------------------------------------
        # Select best fold model
        # -------------------------------------------------

        best_fold_idx = int(np.argmax(fold_auc_scores))

        best_model = fold_models[best_fold_idx]

        best_fold_auc = float(fold_auc_scores[best_fold_idx])

        best_iteration = getattr(
            best_model,
            "best_iteration_",
            None,
        )

        # -------------------------------------------------
        # Save best model
        # -------------------------------------------------

        model_path = MODELS_DIR / f"{model_name.lower()}_model.pkl"

        save_model_artifact(
            best_model,
            model_path,
        )

        # -------------------------------------------------
        # Save feature metadata
        # -------------------------------------------------

        feature_metadata = build_feature_metadata(
            X=X,
            categories=categories,
            model_name=model_name,
            seed=seed,
        )

        feature_metadata.update(
            {
                "best_fold": best_fold_idx + 1,
                "best_fold_roc_auc": best_fold_auc,
                "oof_roc_auc": oof_metrics.get("roc_auc"),
                "oof_ks": oof_metrics.get("ks"),
                "best_iteration": best_iteration,
                "cv_mean_roc_auc": cv_mean_auc,
                "cv_std_roc_auc": cv_std_auc,
            }
        )

        metadata_path = MODELS_DIR / f"{model_name.lower()}_metadata.json"

        save_json(
            feature_metadata,
            metadata_path,
        )

        # -------------------------------------------------
        # Save fold metrics
        # -------------------------------------------------

        fold_report = {
            "model_name": model_name,
            "fold_metrics": fold_metrics,
            "cv_mean_roc_auc": cv_mean_auc,
            "cv_std_roc_auc": cv_std_auc,
            "oof_metrics": oof_metrics,
        }

        fold_report_path = REPORTS_DIR / f"{model_name.lower()}_fold_metrics.json"

        save_json(
            fold_report,
            fold_report_path,
        )

        # -------------------------------------------------
        # MLflow model logging
        # -------------------------------------------------

        try:

            if model_name == "CatBoost":

                mlflow.catboost.log_model(
                    best_model,
                    artifact_path="model",
                )

            else:

                mlflow.sklearn.log_model(
                    best_model,
                    artifact_path="model",
                )

        except Exception:

            logger.exception(
                "MLflow model logging failed. " "The local model has still been saved."
            )

        # -------------------------------------------------
        # Log local artifacts
        # -------------------------------------------------

        mlflow.log_artifact(
            str(metadata_path),
            artifact_path="metadata",
        )

        mlflow.log_artifact(
            str(fold_report_path),
            artifact_path="reports",
        )

        run_id = run.info.run_id

    logger.info(
        "%s training completed in %.2f minutes.",
        model_name,
        training_time_minutes,
    )

    return {
        "model_name": model_name,
        "run_id": run_id,
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "best_fold": best_fold_idx + 1,
        "best_fold_roc_auc": best_fold_auc,
        "best_model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "oof_path": str(oof_path),
        "fold_report_path": str(fold_report_path),
        "training_time_minutes": training_time_minutes,
    }


# =========================================================
# MODEL COMPARISON
# =========================================================


def compare_trained_models(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare trained models using OOF ROC-AUC."""

    if not results:

        raise ValueError("No model results available.")

    metrics_by_model = {
        result["model_name"]: result["oof_metrics"] for result in results
    }

    compare_metrics(metrics_by_model)

    valid_results = [
        result
        for result in results
        if (
            result["oof_metrics"].get("roc_auc") is not None
            and np.isfinite(result["oof_metrics"]["roc_auc"])
        )
    ]

    if not valid_results:

        raise RuntimeError("No model has a valid ROC-AUC score.")

    return max(
        valid_results,
        key=lambda result: result["oof_metrics"]["roc_auc"],
    )


# =========================================================
# SAVE REPORTS
# =========================================================


def save_model_comparison(
    results: list[dict[str, Any]],
    best_model: dict[str, Any],
) -> None:
    """Save model comparison and best model information."""

    ensure_directories()

    comparison = []

    for result in results:

        comparison.append(
            {
                "model": result["model_name"],
                "run_id": result["run_id"],
                **result["oof_metrics"],
            }
        )

    comparison_path = REPORTS_DIR / "model_comparison.json"

    save_json(
        comparison,
        comparison_path,
    )

    metrics = best_model["oof_metrics"]

    best_model_info = {
        "model_name": best_model["model_name"],
        "run_id": best_model["run_id"],
        "best_model_path": best_model["best_model_path"],
        "metadata_path": best_model["metadata_path"],
        "roc_auc": metrics.get("roc_auc"),
        "average_precision": metrics.get("average_precision"),
        "ks": metrics.get("ks"),
        "f1": metrics.get("f1"),
        "precision": metrics.get("precision"),
        "recall": metrics.get("recall"),
        "lift_at_10": metrics.get("lift_at_10"),
        "lift_at_20": metrics.get("lift_at_20"),
        "cv_mean_roc_auc": metrics.get("cv_mean_roc_auc"),
        "cv_std_roc_auc": metrics.get("cv_std_roc_auc"),
    }

    best_model_path = MODELS_DIR / "best_model_info.json"

    save_json(
        best_model_info,
        best_model_path,
    )

    logger.info(
        "Saved comparison report: %s",
        comparison_path,
    )

    logger.info(
        "Saved best model information: %s",
        best_model_path,
    )


# =========================================================
# MAIN PIPELINE
# =========================================================


def main() -> None:
    """Execute the complete multi-model training pipeline."""

    print("\n" + "=" * 75)

    print("CREDIT RISK - MULTI-MODEL TRAINING PIPELINE")

    print("=" * 75)

    ensure_directories()

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    df = load_features()

    applicant_ids = None

    if ID_COLUMN in df.columns:

        applicant_ids = df[ID_COLUMN].to_numpy()

    # -----------------------------------------------------
    # Prepare data
    # -----------------------------------------------------

    X, y = prepare_data(df)

    models_to_train = [
        "LightGBM",
        "XGBoost",
        "CatBoost",
    ]

    results = []

    # -----------------------------------------------------
    # Train models
    # -----------------------------------------------------

    for model_name in models_to_train:

        logger.info(
            "Starting training for %s",
            model_name,
        )

        result = train_model_cv(
            model_name=model_name,
            X=X,
            y=y,
            applicant_ids=applicant_ids,
            n_folds=DEFAULT_N_FOLDS,
            seed=DEFAULT_SEED,
        )

        results.append(result)

    # -----------------------------------------------------
    # Compare models
    # -----------------------------------------------------

    print("\n" + "=" * 75)

    print("FINAL MODEL COMPARISON")

    print("=" * 75)

    best_model = compare_trained_models(results)

    print(f"\nBEST MODEL: {best_model['model_name']}")

    print("OOF ROC-AUC: " f"{best_model['oof_metrics']['roc_auc']:.6f}")

    print(
        "OOF Average Precision: "
        f"{best_model['oof_metrics']['average_precision']:.6f}"
    )

    print("OOF KS: " f"{best_model['oof_metrics']['ks']:.6f}")

    # -----------------------------------------------------
    # Save reports
    # -----------------------------------------------------

    save_model_comparison(
        results,
        best_model,
    )

    print("\n" + "=" * 75)

    print("TRAINING PIPELINE COMPLETED")

    print("=" * 75)

    print(f"Best model: {best_model['model_name']}")

    print(f"Model path: {best_model['best_model_path']}")

    print("Comparison report: " f"{REPORTS_DIR / 'model_comparison.json'}")


if __name__ == "__main__":

    main()
