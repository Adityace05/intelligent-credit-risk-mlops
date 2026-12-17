"""
Baseline LightGBM model for Credit Risk Prediction.

Features:
    - Stratified K-Fold cross-validation
    - Categorical feature support
    - Early stopping
    - Out-of-fold predictions
    - Comprehensive model evaluation
    - Safe model persistence
    - Reproducible training metadata

Note:
    The saved model is the best-performing CV fold model,
    not a final model retrained on the complete dataset.
"""

from __future__ import annotations

import json
import logging
import time

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold

from src.models.utils import (
    evaluate_model,
    print_metrics,
)

# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "train_features.parquet"

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"

OOF_DIR = REPORTS_DIR / "oof"

TARGET_COLUMN = "TARGET"

ID_COLUMN = "SK_ID_CURR"

DEFAULT_SEED = 42

DEFAULT_N_FOLDS = 5

MISSING_CATEGORY = "__MISSING__"

EARLY_STOPPING_ROUNDS = 50


# =========================================================
# DIRECTORY MANAGEMENT
# =========================================================


def ensure_directories() -> None:
    """Create required output directories."""

    for directory in (
        MODELS_DIR,
        REPORTS_DIR,
        OOF_DIR,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )


# =========================================================
# JSON UTILITIES
# =========================================================


def make_json_serializable(
    value: Any,
) -> Any:
    """Convert NumPy and other objects into JSON-compatible values."""

    if isinstance(value, dict):

        return {str(key): make_json_serializable(item) for key, item in value.items()}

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

    if value is pd.NA:
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


def save_json(
    data: dict,
    path: Path,
) -> None:
    """Save JSON atomically."""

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
# MODEL PERSISTENCE
# =========================================================


def save_model_atomically(
    model: Any,
    path: Path,
) -> None:
    """Save a model without leaving a partially written artifact."""

    path = Path(path)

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

        raise FileNotFoundError(f"Feature file not found: {path}")

    if not path.is_file():

        raise ValueError(f"Expected a feature file, received: {path}")

    logger.info(
        "Loading features from %s",
        path,
    )

    df = pd.read_parquet(path)

    if df.empty:

        raise ValueError("Feature dataset is empty.")

    logger.info(
        "Loaded dataset with shape %s",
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
    """Validate the dataset before model training."""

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

        raise ValueError("Target contains non-numeric values.")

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
# DATA PREPARATION
# =========================================================


def prepare_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Separate features and target."""

    validate_dataset(
        df,
        target_col,
    )

    drop_columns = [target_col]

    if ID_COLUMN in df.columns:
        drop_columns.append(ID_COLUMN)

    X = df.drop(columns=drop_columns).copy()

    y = df[target_col].to_numpy(dtype=np.int32)

    if X.empty:

        raise ValueError("No features available for training.")

    if X.isna().all().any():

        columns = X.columns[X.isna().all()].tolist()

        raise ValueError(f"Entirely missing features detected: {columns}")

    numeric_columns = X.select_dtypes(include=[np.number]).columns

    if len(numeric_columns):

        numeric_values = X[numeric_columns].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

        if np.isinf(numeric_values).any():

            raise ValueError("Feature matrix contains infinite values.")

    logger.info(
        "Feature matrix shape: %s",
        X.shape,
    )

    logger.info(
        "Target shape: %s",
        y.shape,
    )

    logger.info(
        "Positive class rate: %.2f%%",
        y.mean() * 100,
    )

    return X, y


# =========================================================
# TRAINING INPUT VALIDATION
# =========================================================


def validate_training_inputs(
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int,
) -> np.ndarray:
    """Validate features, target and CV configuration."""

    if not isinstance(X, pd.DataFrame):

        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:

        raise ValueError("Feature matrix cannot be empty.")

    if X.columns.duplicated().any():

        raise ValueError("Duplicate feature columns detected.")

    if not isinstance(n_folds, (int, np.integer)):

        raise TypeError("n_folds must be an integer.")

    if n_folds < 2:

        raise ValueError("At least two folds are required.")

    y = np.asarray(y)

    if y.ndim != 1:

        raise ValueError("Target must be one-dimensional.")

    if len(X) != len(y):

        raise ValueError("Feature and target lengths do not match.")

    if pd.isna(y).any():

        raise ValueError("Target contains missing values.")

    if not np.isin(y, [0, 1]).all():

        raise ValueError("Target must contain only binary labels 0 and 1.")

    y = y.astype(np.int32)

    class_counts = np.bincount(
        y,
        minlength=2,
    )

    if class_counts.min() < n_folds:

        raise ValueError(
            "Each target class must contain at least "
            f"{n_folds} samples. "
            f"Found: {class_counts.tolist()}"
        )

    if X.isna().all().any():

        columns = X.columns[X.isna().all()].tolist()

        raise ValueError(f"Entirely missing features detected: {columns}")

    numeric_columns = X.select_dtypes(include=[np.number]).columns

    if len(numeric_columns):

        values = X[numeric_columns].to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

        if np.isinf(values).any():

            raise ValueError("Feature matrix contains infinite values.")

    return y


# =========================================================
# CATEGORICAL FEATURE PREPARATION
# =========================================================


def prepare_categorical_features(
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert categorical features to pandas category dtype.

    Missing categorical values receive a consistent token.
    """

    if not isinstance(X, pd.DataFrame):

        raise TypeError("X must be a pandas DataFrame.")

    X = X.copy()

    categorical_columns = X.select_dtypes(
        include=[
            "object",
            "category",
            "string",
        ]
    ).columns.tolist()

    for column in categorical_columns:

        values = X[column].astype("string").fillna(MISSING_CATEGORY).astype(str)

        X[column] = values.astype("category")

    return X


# =========================================================
# BASELINE MODEL CONFIGURATION
# =========================================================


def get_baseline_params(
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Return baseline LightGBM hyperparameters."""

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


# =========================================================
# BASELINE CROSS-VALIDATION
# =========================================================


def train_baseline_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
) -> tuple[list, np.ndarray, dict]:
    """
    Train baseline LightGBM using stratified cross-validation.

    Returns:
        models:
            List of trained fold models.

        oof_predictions:
            Out-of-fold probabilities.

        oof_metrics:
            Overall OOF evaluation metrics.
    """

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    X = prepare_categorical_features(X)

    print("\n" + "=" * 65)
    print("BASELINE LIGHTGBM - CROSS VALIDATION")
    print("=" * 65)

    print(f"Folds: {n_folds}")
    print(f"Samples: {len(X):,}")
    print(f"Features: {X.shape[1]:,}")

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

    models = []

    params = get_baseline_params(seed)

    start_time = time.time()

    # -----------------------------------------------------
    # Train folds
    # -----------------------------------------------------

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(X, y),
        start=1,
    ):

        print(f"\nFold {fold}/{n_folds}")

        X_train = X.iloc[train_idx].copy()

        X_val = X.iloc[val_idx].copy()

        y_train = y[train_idx]

        y_val = y[val_idx]

        model = lgb.LGBMClassifier(**params)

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
                lgb.log_evaluation(period=100),
            ],
        )

        probabilities = model.predict_proba(X_val)[:, 1]

        if not np.all(np.isfinite(probabilities)):

            raise RuntimeError(f"Invalid predictions in fold {fold}.")

        if np.any((probabilities < 0) | (probabilities > 1)):

            raise RuntimeError(f"Invalid probability range in fold {fold}.")

        if prediction_assigned[val_idx].any():

            raise RuntimeError(f"Duplicate OOF assignment in fold {fold}.")

        oof_predictions[val_idx] = probabilities

        prediction_assigned[val_idx] = True

        metrics = evaluate_model(
            y_val,
            probabilities,
        )

        if metrics["roc_auc"] is None:

            raise RuntimeError(f"ROC-AUC unavailable for fold {fold}.")

        # Preserve the CV score for model selection.
        model._cv_roc_auc = float(metrics["roc_auc"])

        model._cv_fold = fold

        models.append(model)

        fold_metrics.append(metrics)

        print(f"ROC-AUC: {metrics['roc_auc']:.6f}")

        print(f"KS: {metrics['ks']}")

        print(f"Best iteration: {model.best_iteration_}")

    # -----------------------------------------------------
    # Validate OOF predictions
    # -----------------------------------------------------

    if not prediction_assigned.all():

        raise RuntimeError("Some observations did not receive OOF predictions.")

    if not np.all(np.isfinite(oof_predictions)):

        raise RuntimeError("OOF predictions contain invalid values.")

    elapsed_seconds = time.time() - start_time

    # -----------------------------------------------------
    # Overall OOF evaluation
    # -----------------------------------------------------

    oof_metrics = evaluate_model(
        y,
        oof_predictions,
    )

    print_metrics(
        oof_metrics,
        model_name="Baseline LightGBM - OOF",
    )

    # -----------------------------------------------------
    # Fold summary
    # -----------------------------------------------------

    fold_aucs = [metrics["roc_auc"] for metrics in fold_metrics]

    mean_auc = float(np.mean(fold_aucs))

    std_auc = float(np.std(fold_aucs))

    oof_metrics["cv_mean_roc_auc"] = mean_auc

    oof_metrics["cv_std_roc_auc"] = std_auc

    oof_metrics["cv_n_folds"] = n_folds

    oof_metrics["cv_seed"] = seed

    print("\n" + "=" * 65)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Mean fold ROC-AUC: {mean_auc:.6f}")

    print(f"ROC-AUC standard deviation: {std_auc:.6f}")

    print(f"OOF ROC-AUC: {oof_metrics['roc_auc']:.6f}")

    print(f"Training time: {elapsed_seconds / 60:.2f} minutes")

    return (
        models,
        oof_predictions,
        oof_metrics,
    )


# =========================================================
# BEST MODEL SELECTION
# =========================================================


def select_best_fold_model(
    models: list,
) -> tuple[Any, int]:
    """Select the model with the highest recorded CV ROC-AUC."""

    if not models:

        raise ValueError("No trained models were provided.")

    scores = []

    for index, model in enumerate(models):

        score = getattr(
            model,
            "_cv_roc_auc",
            None,
        )

        if score is None or not np.isfinite(score):

            raise ValueError(f"Invalid CV ROC-AUC for model at index {index}.")

        scores.append(float(score))

    best_index = int(np.argmax(scores))

    return (
        models[best_index],
        best_index,
    )


# =========================================================
# SAVE MODEL ARTIFACTS
# =========================================================


def save_baseline_artifacts(
    models: list,
    oof_predictions: np.ndarray,
    metrics: dict,
    y: np.ndarray,
    applicant_ids: np.ndarray | None = None,
) -> dict[str, str]:
    """Save baseline model, OOF predictions and metrics."""

    ensure_directories()

    if not models:

        raise ValueError("No trained models were provided.")

    if not isinstance(metrics, dict):

        raise TypeError("metrics must be a dictionary.")

    y = np.asarray(y)

    oof_predictions = np.asarray(
        oof_predictions,
        dtype=np.float64,
    )

    if y.ndim != 1:

        raise ValueError("Target must be one-dimensional.")

    if len(oof_predictions) != len(y):

        raise ValueError("OOF predictions and target lengths do not match.")

    if not np.all(np.isfinite(oof_predictions)):

        raise ValueError("OOF predictions contain invalid values.")

    if not np.isin(y, [0, 1]).all():

        raise ValueError("Target must contain only binary labels.")

    if np.any((oof_predictions < 0) | (oof_predictions > 1)):

        raise ValueError("OOF probabilities must be between 0 and 1.")

    # -----------------------------------------------------
    # Validate applicant IDs
    # -----------------------------------------------------

    if applicant_ids is not None:

        applicant_ids = np.asarray(applicant_ids)

        if applicant_ids.ndim != 1:

            raise ValueError("Applicant IDs must be one-dimensional.")

        if len(applicant_ids) != len(y):

            raise ValueError("Applicant ID count does not match target length.")

        if pd.isna(applicant_ids).any():

            raise ValueError("Applicant IDs contain missing values.")

        if pd.Series(applicant_ids).duplicated().any():

            raise ValueError("Applicant IDs contain duplicates.")

    # -----------------------------------------------------
    # Select best fold model
    # -----------------------------------------------------

    best_model, best_model_index = select_best_fold_model(models)

    best_fold_auc = float(best_model._cv_roc_auc)

    # -----------------------------------------------------
    # Save model
    # -----------------------------------------------------

    model_path = MODELS_DIR / "lightgbm_baseline_model.pkl"

    save_model_atomically(
        best_model,
        model_path,
    )

    # -----------------------------------------------------
    # Save OOF predictions
    # -----------------------------------------------------

    oof_data = pd.DataFrame(
        {
            "y_true": y,
            "y_pred": oof_predictions,
        }
    )

    if applicant_ids is not None:

        oof_data.insert(
            0,
            ID_COLUMN,
            applicant_ids,
        )

    oof_path = OOF_DIR / "baseline_oof_predictions.parquet"

    temporary_oof_path = oof_path.with_name(f"{oof_path.stem}.tmp{oof_path.suffix}")

    try:

        oof_data.to_parquet(
            temporary_oof_path,
            index=False,
        )

        # Verify the saved artifact.
        verification = pd.read_parquet(temporary_oof_path)

        if len(verification) != len(oof_data):

            raise RuntimeError("OOF artifact verification failed.")

        temporary_oof_path.replace(oof_path)

    except Exception:

        if temporary_oof_path.exists():
            temporary_oof_path.unlink()

        raise

    # -----------------------------------------------------
    # Save metrics
    # -----------------------------------------------------

    metrics_path = REPORTS_DIR / "baseline_metrics.json"

    save_json(
        metrics,
        metrics_path,
    )

    # -----------------------------------------------------
    # Save training metadata
    # -----------------------------------------------------

    model_info = {
        "model_name": "LightGBM_Baseline",
        "model_type": "baseline",
        "library": "lightgbm",
        "library_version": lgb.__version__,
        "model_path": str(model_path),
        "best_fold": best_model_index + 1,
        "best_fold_roc_auc": best_fold_auc,
        "oof_roc_auc": metrics.get("roc_auc"),
        "cv_mean_roc_auc": metrics.get("cv_mean_roc_auc"),
        "cv_std_roc_auc": metrics.get("cv_std_roc_auc"),
        "n_folds": metrics.get("cv_n_folds"),
        "random_seed": metrics.get("cv_seed"),
        "best_iteration": getattr(
            best_model,
            "best_iteration_",
            None,
        ),
        "n_features": len(best_model.feature_name_),
        "feature_names": best_model.feature_name_,
        "selection_metric": "fold_roc_auc",
        "metrics_path": str(metrics_path),
        "oof_path": str(oof_path),
        "note": (
            "This is the best-performing CV fold model. "
            "It is not retrained on the complete training dataset."
        ),
    }

    model_info_path = MODELS_DIR / "baseline_model_info.json"

    save_json(
        model_info,
        model_info_path,
    )

    logger.info(
        "Saved baseline model: %s",
        model_path,
    )

    logger.info(
        "Saved OOF predictions: %s",
        oof_path,
    )

    logger.info(
        "Saved metrics: %s",
        metrics_path,
    )

    return {
        "model_path": str(model_path),
        "oof_path": str(oof_path),
        "metrics_path": str(metrics_path),
        "model_info_path": str(model_info_path),
        "best_fold": str(best_model_index + 1),
    }


# =========================================================
# MAIN
# =========================================================


def main() -> tuple[list, dict]:
    """Execute the baseline LightGBM pipeline."""

    print("\n" + "=" * 65)
    print("BASELINE LIGHTGBM - CREDIT RISK")
    print("=" * 65)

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

    # -----------------------------------------------------
    # Train baseline model
    # -----------------------------------------------------

    models, oof_predictions, metrics = train_baseline_cv(
        X,
        y,
        n_folds=DEFAULT_N_FOLDS,
        seed=DEFAULT_SEED,
    )

    # -----------------------------------------------------
    # Save artifacts
    # -----------------------------------------------------

    artifact_paths = save_baseline_artifacts(
        models=models,
        oof_predictions=oof_predictions,
        metrics=metrics,
        y=y,
        applicant_ids=applicant_ids,
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 65)

    print(f"OOF ROC-AUC: {metrics['roc_auc']:.6f}")

    print(f"KS: {metrics['ks']}")

    print(f"Best fold: {artifact_paths['best_fold']}")

    print(f"Model: {artifact_paths['model_path']}")

    print(f"Metrics: {artifact_paths['metrics_path']}")

    return models, metrics


if __name__ == "__main__":

    main()
