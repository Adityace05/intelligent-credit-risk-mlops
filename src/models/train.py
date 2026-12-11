"""
Multi-model training pipeline for the Credit Risk MLOps project.

Models:
    1. LightGBM
    2. XGBoost
    3. CatBoost

Features:
    - Stratified K-Fold cross-validation
    - Out-of-fold predictions
    - MLflow experiment tracking
    - Model evaluation and comparison
    - Best fold model persistence
    - OOF prediction persistence
    - Training metadata persistence
    - Categorical feature handling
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

# ---------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)


# ---------------------------------------------------------
# Project Configuration
# ---------------------------------------------------------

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


# ---------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------


def ensure_directories() -> None:
    """Create required output directories."""

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    OOF_DIR.mkdir(parents=True, exist_ok=True)


def make_json_serializable(value: Any) -> Any:
    """
    Convert NumPy and other non-standard objects into
    JSON-compatible Python objects.
    """

    if isinstance(value, dict):
        return {str(key): make_json_serializable(val) for key, val in value.items()}

    if isinstance(value, list):
        return [make_json_serializable(item) for item in value]

    if isinstance(value, tuple):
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

    return value


def log_available_metrics(
    metrics: dict[str, Any],
    prefix: str = "",
) -> None:
    """
    Log only valid numerical metrics to MLflow.

    None and non-finite values are skipped.
    """

    for metric_name, value in metrics.items():

        if isinstance(value, (int, float, np.integer, np.floating)):

            numeric_value = float(value)

            if np.isfinite(numeric_value):

                mlflow.log_metric(
                    f"{prefix}{metric_name}",
                    numeric_value,
                )


def get_positive_class_probabilities(model, X: pd.DataFrame) -> np.ndarray:
    """
    Return probabilities corresponding to class 1.

    Avoids assuming that class 1 is always at index 1.
    """

    probabilities = model.predict_proba(X)

    classes = np.asarray(model.classes_)

    positive_indices = np.where(classes == 1)[0]

    if len(positive_indices) != 1:
        raise ValueError(
            "The trained model does not contain exactly one positive class (1)."
        )

    positive_index = int(positive_indices[0])

    predictions = probabilities[:, positive_index]

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Model generated invalid prediction probabilities.")

    return predictions.astype(np.float64)


# ---------------------------------------------------------
# Data Loading
# ---------------------------------------------------------


def load_features(
    path: str | Path = FEATURES_PATH,
) -> pd.DataFrame:
    """
    Load engineered training features.
    """

    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.exists():
        raise FileNotFoundError(f"Training feature file not found: {path}")

    logger.info("Loading training features from %s", path)

    df = pd.read_parquet(path)

    if df.empty:
        raise ValueError("Training feature dataset is empty.")

    logger.info("Loaded dataset with shape: %s", df.shape)

    return df


def validate_dataset(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> None:
    """
    Validate the training dataset before model fitting.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if df.empty:
        raise ValueError("Training dataset cannot be empty.")

    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' is missing.")

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate feature columns detected: {duplicates}")

    if df[target_col].isna().any():
        raise ValueError("Target column contains missing values.")

    unique_targets = set(df[target_col].unique())

    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Target must contain only 0 and 1. Found: {unique_targets}")

    if len(unique_targets) != 2:
        raise ValueError("Training data must contain both target classes.")

    if ID_COLUMN in df.columns:

        if df[ID_COLUMN].isna().any():
            raise ValueError(f"{ID_COLUMN} contains missing values.")

        if df[ID_COLUMN].duplicated().any():
            raise ValueError(f"Duplicate applicant IDs found in {ID_COLUMN}.")

    logger.info(
        "Dataset validation successful. Positive rate: %.4f",
        df[target_col].mean(),
    )


def prepare_data(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Separate features and target.

    Removes target and applicant ID from model features.
    """

    validate_dataset(df, target_col)

    drop_columns = [target_col]

    if ID_COLUMN in df.columns:
        drop_columns.append(ID_COLUMN)

    X = df.drop(columns=drop_columns).copy()

    y = df[target_col].to_numpy(dtype=np.int32)

    if X.empty:
        raise ValueError("No feature columns available for training.")

    if X.isna().all().any():
        empty_columns = X.columns[X.isna().all()].tolist()

        raise ValueError(f"Features containing only missing values: {empty_columns}")

    logger.info("Feature matrix shape: %s", X.shape)

    logger.info(
        "Target distribution: %s",
        pd.Series(y).value_counts(normalize=True).to_dict(),
    )

    logger.info(
        "Categorical feature count: %d",
        len(get_categorical_columns(X)),
    )

    return X, y


def get_categorical_columns(
    X: pd.DataFrame,
) -> list[str]:
    """
    Identify categorical and string-based columns.
    """

    categorical_dtypes = [
        "object",
        "category",
        "string",
    ]

    return X.select_dtypes(include=categorical_dtypes).columns.tolist()


def validate_features(X: pd.DataFrame) -> None:
    """
    Validate model feature matrix.
    """

    if X.empty:
        raise ValueError("Feature matrix is empty.")

    if X.columns.duplicated().any():
        raise ValueError("Duplicate feature names detected.")

    numeric_columns = X.select_dtypes(include=[np.number]).columns

    if len(numeric_columns) > 0:

        numeric_data = X[numeric_columns]

        if np.isinf(numeric_data.to_numpy(dtype=np.float64)).any():
            raise ValueError("Feature matrix contains infinite numeric values.")


# ---------------------------------------------------------
# LightGBM Parameters
# ---------------------------------------------------------


def get_lgbm_params() -> dict[str, Any]:
    """
    LightGBM configuration.
    """

    return {
        "objective": "binary",
        "metric": "auc",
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
        "random_state": DEFAULT_SEED,
        "n_jobs": -1,
        "verbosity": -1,
        "is_unbalance": True,
    }


# ---------------------------------------------------------
# XGBoost Parameters
# ---------------------------------------------------------


def get_xgb_params() -> dict[str, Any]:
    """
    XGBoost configuration.

    Native categorical feature support is enabled.
    """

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
        "random_state": DEFAULT_SEED,
        "n_jobs": -1,
        "scale_pos_weight": 3,
        "tree_method": "hist",
        "enable_categorical": True,
        "early_stopping_rounds": 50,
    }


# ---------------------------------------------------------
# CatBoost Parameters
# ---------------------------------------------------------


def get_catboost_params() -> dict[str, Any]:
    """
    CatBoost configuration.
    """

    return {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "random_seed": DEFAULT_SEED,
        "eval_metric": "AUC",
        "loss_function": "Logloss",
        "verbose": False,
        "auto_class_weights": "Balanced",
        "thread_count": -1,
        "early_stopping_rounds": 50,
    }


# ---------------------------------------------------------
# LightGBM Training
# ---------------------------------------------------------


def train_lgbm(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
):
    """
    Train LightGBM with early stopping.
    """

    model = lgb.LGBMClassifier(**get_lgbm_params())

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(
                stopping_rounds=50,
                verbose=False,
            ),
            lgb.log_evaluation(
                period=200,
            ),
        ],
    )

    return model


# ---------------------------------------------------------
# XGBoost Training
# ---------------------------------------------------------


def train_xgb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
):
    """
    Train XGBoost with native categorical support
    and early stopping.
    """

    model = xgb.XGBClassifier(**get_xgb_params())

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    return model


# ---------------------------------------------------------
# CatBoost Data Preparation
# ---------------------------------------------------------


def prepare_catboost_data(
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Prepare categorical features for CatBoost.

    CatBoost accepts categorical columns as strings.
    """

    X_cb = X.copy()

    categorical_columns = get_categorical_columns(X_cb)

    for column in categorical_columns:

        X_cb[column] = (
            X_cb[column]
            .astype("object")
            .where(X_cb[column].notna(), "__MISSING__")
            .astype(str)
        )

    return X_cb, categorical_columns


# ---------------------------------------------------------
# CatBoost Training
# ---------------------------------------------------------


def train_catboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
):
    """
    Train CatBoost with categorical feature support.
    """

    X_train_cb, categorical_columns = prepare_catboost_data(X_train)

    X_val_cb, _ = prepare_catboost_data(X_val)

    model = CatBoostClassifier(**get_catboost_params())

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


# ---------------------------------------------------------
# Model Registry
# ---------------------------------------------------------

MODEL_TRAINERS = {
    "LightGBM": train_lgbm,
    "XGBoost": train_xgb,
    "CatBoost": train_catboost,
}


MODEL_PARAMETERS = {
    "LightGBM": get_lgbm_params,
    "XGBoost": get_xgb_params,
    "CatBoost": get_catboost_params,
}


# ---------------------------------------------------------
# Prediction Helper
# ---------------------------------------------------------


def predict_model(
    model,
    X: pd.DataFrame,
    model_name: str,
) -> np.ndarray:
    """
    Generate positive-class probabilities.

    Handles CatBoost categorical preprocessing.
    """

    if model_name == "CatBoost":

        X_pred, _ = prepare_catboost_data(X)

    else:

        X_pred = X

    return get_positive_class_probabilities(
        model,
        X_pred,
    )


# ---------------------------------------------------------
# Model Training with Stratified CV
# ---------------------------------------------------------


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
    Train a model using Stratified K-Fold cross-validation.

    Saves:
        - OOF predictions
        - Fold metrics
        - Best fold model
        - MLflow run
    """

    if model_name not in MODEL_TRAINERS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: {list(MODEL_TRAINERS.keys())}"
        )

    if len(X) != len(y):
        raise ValueError("Feature matrix and target length mismatch.")

    if n_folds < 2:
        raise ValueError("n_folds must be at least 2.")

    class_counts = np.bincount(y)

    if len(class_counts) < 2 or np.min(class_counts) < n_folds:
        raise ValueError("Each target class must contain at least n_folds samples.")

    validate_features(X)

    ensure_directories()

    logger.info(
        "Starting %s training with %d-fold cross-validation.",
        model_name,
        n_folds,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_DIR.as_uri())

    mlflow.set_experiment(mlflow_exp)

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    oof_predictions = np.zeros(
        len(X),
        dtype=np.float64,
    )

    prediction_assigned = np.zeros(
        len(X),
        dtype=bool,
    )

    fold_metrics = []

    fold_models = []

    params = MODEL_PARAMETERS[model_name]()

    training_start = time.time()

    with mlflow.start_run(run_name=model_name) as run:

        # -------------------------------------------------
        # Log Parameters
        # -------------------------------------------------

        mlflow.log_params(
            {
                key: value
                for key, value in params.items()
                if isinstance(
                    value,
                    (str, int, float, bool),
                )
            }
        )

        mlflow.log_param(
            "model_type",
            model_name,
        )

        mlflow.log_param(
            "n_folds",
            n_folds,
        )

        mlflow.log_param(
            "n_features",
            X.shape[1],
        )

        mlflow.log_param(
            "n_samples",
            X.shape[0],
        )

        mlflow.log_param(
            "random_seed",
            seed,
        )

        mlflow.log_param(
            "categorical_features",
            len(get_categorical_columns(X)),
        )

        # -------------------------------------------------
        # Cross Validation
        # -------------------------------------------------

        for fold, (train_idx, val_idx) in enumerate(
            skf.split(X, y),
            start=1,
        ):

            logger.info(
                "Training %s | Fold %d/%d",
                model_name,
                fold,
                n_folds,
            )

            X_train = X.iloc[train_idx].copy()

            X_val = X.iloc[val_idx].copy()

            y_train = y[train_idx]

            y_val = y[val_idx]

            # ---------------------------------------------
            # Train
            # ---------------------------------------------

            trainer = MODEL_TRAINERS[model_name]

            model = trainer(
                X_train,
                y_train,
                X_val,
                y_val,
            )

            # ---------------------------------------------
            # Predict
            # ---------------------------------------------

            val_predictions = predict_model(
                model,
                X_val,
                model_name,
            )

            oof_predictions[val_idx] = val_predictions

            prediction_assigned[val_idx] = True

            # ---------------------------------------------
            # Evaluate
            # ---------------------------------------------

            metrics = evaluate_model(
                y_val,
                val_predictions,
            )

            fold_metrics.append(metrics)

            fold_models.append(model)

            print_metrics(
                metrics,
                model_name=f"{model_name} - Fold {fold}",
            )

            # ---------------------------------------------
            # MLflow Fold Logging
            # ---------------------------------------------

            log_available_metrics(
                metrics,
                prefix=f"fold_{fold}_",
            )

            # ---------------------------------------------
            # Fold Metadata
            # ---------------------------------------------

            logger.info(
                "%s Fold %d completed | ROC-AUC: %s | KS: %s",
                model_name,
                fold,
                metrics["roc_auc"],
                metrics["ks"],
            )

        # -------------------------------------------------
        # Cross Validation Completion
        # -------------------------------------------------

        if not prediction_assigned.all():
            raise RuntimeError("Some observations did not receive OOF predictions.")

        if not np.all(np.isfinite(oof_predictions)):
            raise RuntimeError("OOF predictions contain invalid values.")

        training_time_seconds = time.time() - training_start

        training_time_minutes = training_time_seconds / 60

        # -------------------------------------------------
        # Overall OOF Evaluation
        # -------------------------------------------------

        logger.info(
            "Evaluating overall OOF performance for %s.",
            model_name,
        )

        oof_metrics = evaluate_model(
            y,
            oof_predictions,
        )

        print_metrics(
            oof_metrics,
            model_name=f"{model_name} - Overall OOF",
        )

        # -------------------------------------------------
        # MLflow Overall Metrics
        # -------------------------------------------------

        log_available_metrics(
            oof_metrics,
            prefix="oof_",
        )

        mlflow.log_metric(
            "training_time_minutes",
            float(training_time_minutes),
        )

        # -------------------------------------------------
        # Save OOF Predictions
        # -------------------------------------------------

        oof_filename = f"{model_name.lower()}_oof.parquet"

        oof_path = OOF_DIR / oof_filename

        oof_data = pd.DataFrame(
            {
                "y_true": y,
                "y_pred": oof_predictions,
            }
        )

        if applicant_ids is not None:

            if len(applicant_ids) != len(y):
                raise ValueError("Applicant ID length does not match target length.")

            oof_data.insert(
                0,
                ID_COLUMN,
                applicant_ids,
            )

        oof_data.to_parquet(
            oof_path,
            index=False,
        )

        mlflow.log_artifact(
            str(oof_path),
            artifact_path="oof_predictions",
        )

        # -------------------------------------------------
        # Select Best Fold Model
        # -------------------------------------------------

        fold_auc_scores = [metrics["roc_auc"] for metrics in fold_metrics]

        if any(score is None for score in fold_auc_scores):
            raise RuntimeError(
                "Unable to select best fold model because ROC-AUC is unavailable."
            )

        best_fold_idx = int(np.argmax(fold_auc_scores))

        best_model = fold_models[best_fold_idx]

        best_fold_auc = float(fold_auc_scores[best_fold_idx])

        # -------------------------------------------------
        # Save Model
        # -------------------------------------------------

        model_filename = f"{model_name.lower()}_model.pkl"

        model_path = MODELS_DIR / model_filename

        joblib.dump(
            best_model,
            model_path,
            compress=3,
        )

        logger.info(
            "Saved best fold model to %s",
            model_path,
        )

        # -------------------------------------------------
        # Save Feature Metadata
        # -------------------------------------------------

        feature_metadata = {
            "model_name": model_name,
            "feature_columns": X.columns.tolist(),
            "categorical_columns": get_categorical_columns(X),
            "n_features": int(X.shape[1]),
            "n_training_samples": int(X.shape[0]),
            "best_fold": int(best_fold_idx + 1),
            "best_fold_roc_auc": best_fold_auc,
            "random_seed": int(seed),
        }

        metadata_path = MODELS_DIR / f"{model_name.lower()}_metadata.json"

        with open(
            metadata_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                make_json_serializable(feature_metadata),
                file,
                indent=4,
            )

        # -------------------------------------------------
        # MLflow Model Logging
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
            logger.exception("Failed to log model artifact to MLflow.")

        # -------------------------------------------------
        # Run Information
        # -------------------------------------------------

        run_id = run.info.run_id

        logger.info(
            "MLflow run completed: %s",
            run_id,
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
        "training_time_minutes": training_time_minutes,
    }


# ---------------------------------------------------------
# Model Comparison
# ---------------------------------------------------------


def compare_trained_models(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Compare all trained models using OOF metrics.
    """

    if not results:
        raise ValueError("No model results available for comparison.")

    metrics_by_model = {
        result["model_name"]: result["oof_metrics"] for result in results
    }

    compare_metrics(metrics_by_model)

    valid_results = [
        result for result in results if result["oof_metrics"].get("roc_auc") is not None
    ]

    if not valid_results:
        raise RuntimeError("No model has a valid ROC-AUC score.")

    sorted_results = sorted(
        valid_results,
        key=lambda result: result["oof_metrics"]["roc_auc"],
        reverse=True,
    )

    return sorted_results[0]


# ---------------------------------------------------------
# Save Training Reports
# ---------------------------------------------------------


def save_model_comparison(
    results: list[dict[str, Any]],
    best_model: dict[str, Any],
) -> None:
    """
    Save model comparison and best model information.
    """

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

    with open(
        comparison_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            make_json_serializable(comparison),
            file,
            indent=4,
        )

    best_metrics = best_model["oof_metrics"]

    best_model_info = {
        "model_name": best_model["model_name"],
        "run_id": best_model["run_id"],
        "best_model_path": best_model["best_model_path"],
        "metadata_path": best_model["metadata_path"],
        "roc_auc": best_metrics["roc_auc"],
        "average_precision": best_metrics["average_precision"],
        "ks": best_metrics["ks"],
        "f1": best_metrics["f1"],
        "precision": best_metrics["precision"],
        "recall": best_metrics["recall"],
        "lift_at_10": best_metrics["lift_at_10"],
        "lift_at_20": best_metrics["lift_at_20"],
    }

    best_model_path = MODELS_DIR / "best_model_info.json"

    with open(
        best_model_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            make_json_serializable(best_model_info),
            file,
            indent=4,
        )

    logger.info(
        "Saved model comparison to %s",
        comparison_path,
    )

    logger.info(
        "Saved best model information to %s",
        best_model_path,
    )


# ---------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------


def main() -> None:
    """
    Execute the complete multi-model training pipeline.
    """

    print("\n" + "=" * 75)
    print("CREDIT RISK - MULTI-MODEL TRAINING PIPELINE")
    print("=" * 75)

    ensure_directories()

    # -----------------------------------------------------
    # Load Dataset
    # -----------------------------------------------------

    df = load_features()

    applicant_ids = None

    if ID_COLUMN in df.columns:

        applicant_ids = df[ID_COLUMN].to_numpy()

    X, y = prepare_data(df)

    # -----------------------------------------------------
    # Train Models
    # -----------------------------------------------------

    models_to_train = [
        "LightGBM",
        "XGBoost",
        "CatBoost",
    ]

    results = []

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
    # Compare Models
    # -----------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    best_model = compare_trained_models(results)

    print("\n" + "-" * 75)

    print(f"BEST MODEL: {best_model['model_name']}")

    print(f"OOF ROC-AUC: {best_model['oof_metrics']['roc_auc']:.6f}")

    print(
        f"OOF Average Precision: "
        f"{best_model['oof_metrics']['average_precision']:.6f}"
    )

    print(f"OOF KS: {best_model['oof_metrics']['ks']:.6f}")

    print("-" * 75)

    # -----------------------------------------------------
    # Save Reports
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

    print(f"Comparison report: {REPORTS_DIR / 'model_comparison.json'}")


# ---------------------------------------------------------
# Entry Point
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
