"""
Optuna hyperparameter tuning for LightGBM Credit Risk Model.

Features:
    - Bayesian optimization using TPE
    - Stratified K-Fold cross-validation
    - Median pruning
    - Early stopping
    - MLflow experiment tracking
    - Out-of-fold predictions
    - Final model training on 100% of training data
    - Feature metadata persistence
    - Training reports

Important:
    The final model is trained on the complete training dataset.
    Its OOF metrics are calculated separately using cross-validation.
"""

from __future__ import annotations

import json
import logging
import time

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import mlflow.lightgbm

import numpy as np
import optuna
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.utils import (
    evaluate_model,
    print_metrics,
)

from src.models.train import (
    load_features,
    prepare_data,
    get_categorical_columns,
    get_feature_defaults,
    MISSING_CATEGORY,
)

# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "models"

REPORTS_DIR = PROJECT_ROOT / "reports"

OOF_DIR = REPORTS_DIR / "oof"

FEATURES_PATH = PROJECT_ROOT / "data" / "features" / "train_features.parquet"

MLFLOW_TRACKING_DIR = PROJECT_ROOT / "mlruns"

TARGET_COLUMN = "TARGET"

ID_COLUMN = "SK_ID_CURR"

DEFAULT_SEED = 42

DEFAULT_N_FOLDS = 3

DEFAULT_N_TRIALS = 30

DEFAULT_TIMEOUT_MIN = 45

EARLY_STOPPING_ROUNDS = 75

FINAL_EARLY_STOPPING_ROUNDS = 100

MLFLOW_EXPERIMENT = "credit-risk-default"


# =========================================================
# DIRECTORY MANAGEMENT
# =========================================================


def ensure_directories() -> None:
    """Create required output directories."""

    for directory in (
        MODELS_DIR,
        REPORTS_DIR,
        OOF_DIR,
        MLFLOW_TRACKING_DIR,
    ):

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

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    if value is pd.NA:
        return None

    return value


def save_json(
    data: dict | list,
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


def save_parquet_atomically(
    df: pd.DataFrame,
    path: Path,
) -> None:
    """Save a DataFrame as Parquet and verify the artifact."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_name(f"{path.stem}.tmp{path.suffix}")

    try:

        df.to_parquet(
            temporary_path,
            index=False,
        )

        verification = pd.read_parquet(temporary_path)

        if len(verification) != len(df):

            raise RuntimeError("Parquet artifact verification failed.")

        temporary_path.replace(path)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


def save_model_atomically(
    model: Any,
    path: Path,
) -> None:
    """Save a model using a temporary file."""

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
# MLFLOW CONFIGURATION
# =========================================================


def setup_mlflow() -> None:
    """Configure local MLflow tracking."""

    MLFLOW_TRACKING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_DIR.resolve().as_uri())

    mlflow.set_experiment(MLFLOW_EXPERIMENT)


def log_metrics_safely(
    metrics: dict[str, Any],
    prefix: str = "",
) -> None:
    """Log valid numerical metrics to MLflow."""

    for name, value in metrics.items():

        if isinstance(
            value,
            (int, float, np.integer, np.floating),
        ):

            numeric_value = float(value)

            if np.isfinite(numeric_value):

                mlflow.log_metric(
                    f"{prefix}{name}",
                    numeric_value,
                )


def log_parameters(
    parameters: dict[str, Any],
) -> None:
    """Log parameters to MLflow."""

    for key, value in parameters.items():

        if value is None:
            continue

        if isinstance(
            value,
            (dict, list, tuple),
        ):

            value = json.dumps(make_json_serializable(value))

        mlflow.log_param(
            str(key),
            str(value),
        )


# =========================================================
# INPUT VALIDATION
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

        raise ValueError("Feature matrix contains duplicate columns.")

    if not all(isinstance(column, str) for column in X.columns):

        raise ValueError("All feature names must be strings.")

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

    return y


def validate_tuning_configuration(
    n_trials: int,
    timeout_min: int,
    n_folds: int,
) -> None:
    """Validate Optuna tuning configuration."""

    if not isinstance(n_trials, int) or n_trials < 1:

        raise ValueError("n_trials must be a positive integer.")

    if not isinstance(timeout_min, (int, float)):

        raise TypeError("timeout_min must be numeric.")

    if not np.isfinite(timeout_min) or timeout_min <= 0:

        raise ValueError("timeout_min must be greater than zero.")

    if not isinstance(n_folds, int) or n_folds < 2:

        raise ValueError("n_folds must be an integer of at least 2.")


# =========================================================
# CATEGORICAL FEATURE HANDLING
# =========================================================


def prepare_lightgbm_features(
    X: pd.DataFrame,
    categories: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """
    Prepare categorical features for LightGBM.

    Uses a consistent category vocabulary.

    Unknown categories are mapped to MISSING_CATEGORY.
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

    return X


def build_category_vocabularies(
    X: pd.DataFrame,
) -> dict[str, list[str]]:
    """Extract categorical vocabularies for model serving."""

    vocabularies = {}

    for column in get_categorical_columns(X):

        if isinstance(
            X[column].dtype,
            pd.CategoricalDtype,
        ):

            categories = [str(value) for value in X[column].cat.categories]

        else:

            categories = sorted(X[column].dropna().astype(str).unique().tolist())

        if MISSING_CATEGORY not in categories:

            categories.append(MISSING_CATEGORY)

        vocabularies[column] = categories

    return vocabularies


# =========================================================
# OPTUNA SEARCH SPACE
# =========================================================


def suggest_lgbm_params(
    trial: optuna.Trial,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Define the LightGBM hyperparameter search space."""

    return {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.1,
            log=True,
        ),
        "num_leaves": trial.suggest_int(
            "num_leaves",
            15,
            127,
        ),
        "max_depth": trial.suggest_int(
            "max_depth",
            3,
            12,
        ),
        "min_child_samples": trial.suggest_int(
            "min_child_samples",
            10,
            100,
        ),
        "feature_fraction": trial.suggest_float(
            "feature_fraction",
            0.5,
            1.0,
        ),
        "bagging_fraction": trial.suggest_float(
            "bagging_fraction",
            0.5,
            1.0,
        ),
        "bagging_freq": trial.suggest_int(
            "bagging_freq",
            1,
            10,
        ),
        "reg_alpha": trial.suggest_float(
            "reg_alpha",
            1e-3,
            10.0,
            log=True,
        ),
        "reg_lambda": trial.suggest_float(
            "reg_lambda",
            1e-3,
            10.0,
            log=True,
        ),
        "min_split_gain": trial.suggest_float(
            "min_split_gain",
            0.0,
            1.0,
        ),
        "n_estimators": 2000,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "is_unbalance": True,
    }


# =========================================================
# OPTUNA OBJECTIVE
# =========================================================


def objective(
    trial: optuna.Trial,
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = DEFAULT_N_FOLDS,
    seed: int = DEFAULT_SEED,
) -> float:
    """
    Optuna objective function.

    Returns mean validation ROC-AUC across folds.
    """

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    X = prepare_lightgbm_features(X)

    params = suggest_lgbm_params(
        trial,
        seed,
    )

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    fold_aucs = []

    fold_best_iterations = []

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(X, y),
        start=1,
    ):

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
                )
            ],
        )

        probabilities = model.predict_proba(X_val)[:, 1]

        if not np.all(np.isfinite(probabilities)):

            raise RuntimeError(f"Invalid predictions in fold {fold}.")

        auc = roc_auc_score(
            y_val,
            probabilities,
        )

        fold_aucs.append(float(auc))

        best_iteration = model.best_iteration_ or params["n_estimators"]

        fold_best_iterations.append(int(best_iteration))

        # Report intermediate result for pruning.
        trial.report(
            float(np.mean(fold_aucs)),
            step=fold,
        )

        if trial.should_prune():

            raise optuna.TrialPruned(f"Trial pruned after fold {fold}.")

    mean_auc = float(np.mean(fold_aucs))

    trial.set_user_attr(
        "fold_aucs",
        fold_aucs,
    )

    trial.set_user_attr(
        "best_iterations",
        fold_best_iterations,
    )

    trial.set_user_attr(
        "mean_best_iteration",
        int(np.median(fold_best_iterations)),
    )

    trial.set_user_attr(
        "std_fold_auc",
        float(np.std(fold_aucs)),
    )

    return mean_auc


# =========================================================
# HYPERPARAMETER TUNING
# =========================================================


def tune_lgbm(
    X: pd.DataFrame,
    y: np.ndarray,
    n_trials: int = DEFAULT_N_TRIALS,
    n_folds: int = DEFAULT_N_FOLDS,
    timeout_min: int = DEFAULT_TIMEOUT_MIN,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """
    Run Optuna hyperparameter optimization for LightGBM.

    Returns:
        Best parameters
        Best CV ROC-AUC
        Best iteration information
        Trial statistics
    """

    validate_tuning_configuration(
        n_trials,
        timeout_min,
        n_folds,
    )

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    X = prepare_lightgbm_features(X)

    print("\n" + "=" * 65)

    print("OPTUNA HYPERPARAMETER TUNING - LIGHTGBM")

    print("=" * 65)

    print(
        f"Trials: {n_trials} | "
        f"Folds: {n_folds} | "
        f"Timeout: {timeout_min} minutes"
    )

    sampler = optuna.samplers.TPESampler(seed=seed)

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=1,
        interval_steps=1,
    )

    study = optuna.create_study(
        direction="maximize",
        study_name="lgbm_credit_risk",
        sampler=sampler,
        pruner=pruner,
    )

    start_time = time.time()

    def trial_callback(
        current_study: optuna.Study,
        trial: optuna.Trial,
    ) -> None:

        elapsed_minutes = (time.time() - start_time) / 60

        score = f"{trial.value:.5f}" if trial.value is not None else "Pruned/Failed"

        completed = [
            item
            for item in current_study.trials
            if item.state == optuna.trial.TrialState.COMPLETE
        ]

        best_score = f"{current_study.best_value:.5f}" if completed else "N/A"

        print(
            f"[{elapsed_minutes:.1f} min] "
            f"Trial {trial.number + 1}/{n_trials} | "
            f"Score: {score} | "
            f"Best: {best_score}"
        )

    study.optimize(
        lambda trial: objective(
            trial,
            X,
            y,
            n_folds=n_folds,
            seed=seed,
        ),
        n_trials=n_trials,
        timeout=timeout_min * 60,
        callbacks=[trial_callback],
        show_progress_bar=False,
        gc_after_trial=True,
    )

    elapsed_minutes = (time.time() - start_time) / 60

    completed_trials = [
        trial
        for trial in study.trials
        if trial.state == optuna.trial.TrialState.COMPLETE
    ]

    pruned_trials = [
        trial for trial in study.trials if trial.state == optuna.trial.TrialState.PRUNED
    ]

    failed_trials = [
        trial for trial in study.trials if trial.state == optuna.trial.TrialState.FAIL
    ]

    if not completed_trials:

        raise RuntimeError("Optuna did not complete any successful trials.")

    best_trial = study.best_trial

    best_iterations = best_trial.user_attrs.get(
        "best_iterations",
        [],
    )

    if best_iterations:

        final_n_estimators = int(np.median(best_iterations))

    else:

        final_n_estimators = 1000

    result = {
        "best_auc": float(best_trial.value),
        "best_params": best_trial.params,
        "best_trial": int(best_trial.number),
        "best_iterations": best_iterations,
        "final_n_estimators": final_n_estimators,
        "fold_aucs": best_trial.user_attrs.get(
            "fold_aucs",
            [],
        ),
        "fold_auc_std": best_trial.user_attrs.get("std_fold_auc"),
        "n_trials_requested": int(n_trials),
        "n_trials_completed": len(completed_trials),
        "n_trials_pruned": len(pruned_trials),
        "n_trials_failed": len(failed_trials),
        "elapsed_min": float(elapsed_minutes),
        "seed": int(seed),
        "n_folds": int(n_folds),
        "timeout_min": float(timeout_min),
    }

    print("\n" + "=" * 65)

    print("OPTUNA TUNING COMPLETED")

    print("=" * 65)

    print(f"Best ROC-AUC: {result['best_auc']:.6f}")

    print(f"Best trial: {result['best_trial']}")

    print(f"Final estimators: {result['final_n_estimators']}")

    print(f"Completed trials: {result['n_trials_completed']}")

    print(f"Pruned trials: {result['n_trials_pruned']}")

    print(f"Failed trials: {result['n_trials_failed']}")

    print(f"Elapsed time: {elapsed_minutes:.2f} minutes")

    print("\nBest parameters:")

    for key, value in best_trial.params.items():

        print(f"  {key}: {value}")

    return result


# =========================================================
# FEATURE METADATA
# =========================================================


def build_tuned_metadata(
    X: pd.DataFrame,
    best_params: dict[str, Any],
    seed: int,
    best_auc: float,
) -> dict[str, Any]:
    """Create feature metadata compatible with model serving."""

    categorical_columns = get_categorical_columns(X)

    category_vocabularies = build_category_vocabularies(X)

    defaults = get_feature_defaults(
        X,
        categorical_columns,
    )

    return {
        "metadata_version": "2.1",
        "model_name": "LightGBM_Tuned",
        "feature_columns": X.columns.tolist(),
        "categorical_columns": categorical_columns,
        "category_vocabularies": category_vocabularies,
        "feature_defaults": defaults,
        "n_features": int(X.shape[1]),
        "n_training_samples": int(X.shape[0]),
        "random_seed": int(seed),
        "best_cv_roc_auc": float(best_auc),
        "best_params": best_params,
        "missing_category_token": MISSING_CATEGORY,
    }


# =========================================================
# FINAL MODEL TRAINING
# =========================================================


def train_final_model(
    X: pd.DataFrame,
    y: np.ndarray,
    best_params: dict,
    n_folds: int = 5,
    seed: int = DEFAULT_SEED,
    applicant_ids: np.ndarray | None = None,
    final_n_estimators: int | None = None,
) -> dict[str, Any]:
    """
    Evaluate tuned LightGBM using cross-validation,
    then train the final model on 100% of training data.

    Saves:
        - Final model
        - OOF predictions
        - Feature metadata
        - Fold metrics
        - MLflow artifacts

    The deployed model is trained on the complete dataset.
    """

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    X = prepare_lightgbm_features(X)

    if not isinstance(best_params, dict):

        raise TypeError("best_params must be a dictionary.")

    allowed_parameters = {
        "learning_rate",
        "num_leaves",
        "max_depth",
        "min_child_samples",
        "feature_fraction",
        "bagging_fraction",
        "bagging_freq",
        "reg_alpha",
        "reg_lambda",
        "min_split_gain",
    }

    unexpected_parameters = set(best_params) - allowed_parameters

    if unexpected_parameters:

        raise ValueError(
            "Unexpected tuned parameters: " f"{sorted(unexpected_parameters)}"
        )

    if applicant_ids is not None:

        applicant_ids = np.asarray(applicant_ids)

        if applicant_ids.ndim != 1:

            raise ValueError("Applicant IDs must be one-dimensional.")

        if len(applicant_ids) != len(y):

            raise ValueError("Applicant ID count does not match training samples.")

        if pd.isna(applicant_ids).any():

            raise ValueError("Applicant IDs contain missing values.")

        if pd.Series(applicant_ids).duplicated().any():

            raise ValueError("Applicant IDs contain duplicates.")

    if final_n_estimators is not None:

        if (
            not isinstance(final_n_estimators, (int, np.integer))
            or final_n_estimators < 1
        ):

            raise ValueError("final_n_estimators must be a positive integer.")

    print("\n" + "=" * 65)

    print("TRAINING TUNED LIGHTGBM MODEL")

    print("=" * 65)

    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 2000,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "is_unbalance": True,
        **best_params,
    }

    ensure_directories()

    setup_mlflow()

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

    fold_best_iterations = []

    training_start = time.time()

    with mlflow.start_run(run_name="LightGBM_Tuned") as run:

        # -------------------------------------------------
        # LOG PARAMETERS
        # -------------------------------------------------

        log_parameters(
            {
                **params,
                "tuning": "Optuna TPE",
                "n_folds": n_folds,
                "random_seed": seed,
                "n_samples": len(X),
                "n_features": X.shape[1],
            }
        )

        # -------------------------------------------------
        # CROSS-VALIDATION
        # -------------------------------------------------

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
                        stopping_rounds=FINAL_EARLY_STOPPING_ROUNDS,
                        verbose=False,
                    ),
                    lgb.log_evaluation(period=300),
                ],
            )

            probabilities = model.predict_proba(X_val)[:, 1]

            if not np.all(np.isfinite(probabilities)):

                raise RuntimeError(f"Invalid predictions in fold {fold}.")

            if np.any((probabilities < 0) | (probabilities > 1)):

                raise RuntimeError(f"Invalid probability range in fold {fold}.")

            if prediction_assigned[val_idx].any():

                raise RuntimeError(f"Duplicate OOF assignments in fold {fold}.")

            oof_predictions[val_idx] = probabilities

            prediction_assigned[val_idx] = True

            metrics = evaluate_model(
                y_val,
                probabilities,
            )

            if metrics["roc_auc"] is None:

                raise RuntimeError(f"ROC-AUC unavailable for fold {fold}.")

            fold_metrics.append(metrics)

            best_iteration = model.best_iteration_ or params["n_estimators"]

            fold_best_iterations.append(int(best_iteration))

            print(
                f"Fold {fold} | "
                f"ROC-AUC: {metrics['roc_auc']:.6f} | "
                f"KS: {metrics['ks']}"
            )

            log_metrics_safely(
                metrics,
                prefix=f"fold_{fold}_",
            )

        # -------------------------------------------------
        # VALIDATE OOF PREDICTIONS
        # -------------------------------------------------

        if not prediction_assigned.all():

            raise RuntimeError("Some observations did not receive OOF predictions.")

        if not np.all(np.isfinite(oof_predictions)):

            raise RuntimeError("OOF predictions contain missing or invalid values.")

        # -------------------------------------------------
        # OVERALL OOF EVALUATION
        # -------------------------------------------------

        oof_metrics = evaluate_model(
            y,
            oof_predictions,
        )

        print_metrics(
            oof_metrics,
            model_name="Tuned LightGBM - OOF",
        )

        log_metrics_safely(
            oof_metrics,
            prefix="oof_",
        )

        fold_auc_scores = [metrics["roc_auc"] for metrics in fold_metrics]

        cv_mean_auc = float(np.mean(fold_auc_scores))

        cv_std_auc = float(np.std(fold_auc_scores))

        oof_metrics["cv_mean_roc_auc"] = cv_mean_auc

        oof_metrics["cv_std_roc_auc"] = cv_std_auc

        oof_metrics["cv_n_folds"] = n_folds

        # -------------------------------------------------
        # DETERMINE FINAL ESTIMATOR COUNT
        # -------------------------------------------------

        recommended_estimators = int(np.median(fold_best_iterations))

        if final_n_estimators is not None:

            recommended_estimators = int(final_n_estimators)

        # -------------------------------------------------
        # TRAIN FINAL MODEL ON COMPLETE DATA
        # -------------------------------------------------

        final_params = params.copy()

        final_params["n_estimators"] = recommended_estimators

        print("\nTraining final model on 100% of training data...")

        final_model = lgb.LGBMClassifier(**final_params)

        final_model.fit(
            X,
            y,
        )

        # -------------------------------------------------
        # SAVE FINAL MODEL
        # -------------------------------------------------

        model_path = MODELS_DIR / "lightgbm_tuned_model.pkl"

        save_model_atomically(
            final_model,
            model_path,
        )

        # -------------------------------------------------
        # SAVE FEATURE METADATA
        # -------------------------------------------------

        metadata = build_tuned_metadata(
            X=X,
            best_params=final_params,
            seed=seed,
            best_auc=oof_metrics["roc_auc"],
        )

        metadata.update(
            {
                "final_n_estimators": recommended_estimators,
                "oof_roc_auc": oof_metrics["roc_auc"],
                "oof_ks": oof_metrics["ks"],
                "cv_mean_roc_auc": cv_mean_auc,
                "cv_std_roc_auc": cv_std_auc,
                "cv_n_folds": n_folds,
            }
        )

        metadata_path = MODELS_DIR / "lightgbm_tuned_metadata.json"

        save_json(
            metadata,
            metadata_path,
        )

        # -------------------------------------------------
        # SAVE OOF PREDICTIONS
        # -------------------------------------------------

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

        oof_path = OOF_DIR / "lightgbm_tuned_oof.parquet"

        save_parquet_atomically(
            oof_data,
            oof_path,
        )

        # -------------------------------------------------
        # SAVE FOLD METRICS
        # -------------------------------------------------

        fold_report = {
            "model_name": "LightGBM_Tuned",
            "fold_metrics": fold_metrics,
            "cv_mean_roc_auc": cv_mean_auc,
            "cv_std_roc_auc": cv_std_auc,
            "oof_metrics": oof_metrics,
            "fold_best_iterations": fold_best_iterations,
            "final_n_estimators": recommended_estimators,
        }

        fold_report_path = REPORTS_DIR / "tuned_model_fold_metrics.json"

        save_json(
            fold_report,
            fold_report_path,
        )

        # -------------------------------------------------
        # MLFLOW ARTIFACTS
        # -------------------------------------------------

        try:

            mlflow.lightgbm.log_model(
                final_model,
                artifact_path="model",
            )

        except Exception:

            logger.exception(
                "MLflow model logging failed. "
                "The local model was saved successfully."
            )

        mlflow.log_artifact(
            str(metadata_path),
            artifact_path="metadata",
        )

        mlflow.log_artifact(
            str(oof_path),
            artifact_path="oof_predictions",
        )

        mlflow.log_artifact(
            str(fold_report_path),
            artifact_path="reports",
        )

        # -------------------------------------------------
        # TRAINING SUMMARY
        # -------------------------------------------------

        elapsed_seconds = time.time() - training_start

        elapsed_minutes = elapsed_seconds / 60

        mlflow.log_metric(
            "training_time_minutes",
            elapsed_minutes,
        )

        mlflow.log_metric(
            "final_n_estimators",
            recommended_estimators,
        )

        mlflow.log_metric(
            "cv_mean_roc_auc",
            cv_mean_auc,
        )

        mlflow.log_metric(
            "cv_std_roc_auc",
            cv_std_auc,
        )

        run_id = run.info.run_id

    print("\n" + "=" * 65)

    print("TUNED MODEL TRAINING COMPLETED")

    print("=" * 65)

    print(f"OOF ROC-AUC: {oof_metrics['roc_auc']:.6f}")

    print(f"Final estimators: {recommended_estimators}")

    print(f"Final model trained on: {len(X):,} observations")

    print(f"Model path: {model_path}")

    return {
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "run_id": run_id,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "oof_path": str(oof_path),
        "fold_report_path": str(fold_report_path),
        "final_n_estimators": recommended_estimators,
        "training_time_minutes": elapsed_minutes,
    }


# =========================================================
# MAIN PIPELINE
# =========================================================


def main() -> None:
    """Execute the complete Optuna tuning pipeline."""

    print("\n" + "=" * 65)

    print("OPTUNA TUNING - LIGHTGBM CREDIT RISK")

    print("=" * 65)

    ensure_directories()

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    df = load_features(FEATURES_PATH)

    applicant_ids = None

    if ID_COLUMN in df.columns:

        applicant_ids = df[ID_COLUMN].to_numpy()

    X, y = prepare_data(df)

    # -----------------------------------------------------
    # RUN OPTUNA
    # -----------------------------------------------------

    tuning_results = tune_lgbm(
        X=X,
        y=y,
        n_trials=15,
        n_folds=3,
        timeout_min=20,
        seed=DEFAULT_SEED,
    )

    # -----------------------------------------------------
    # SAVE BEST PARAMETERS
    # -----------------------------------------------------

    tuning_results_path = REPORTS_DIR / "optuna_best_params.json"

    save_json(
        tuning_results,
        tuning_results_path,
    )

    print(f"\nSaved tuning results: {tuning_results_path}")

    # -----------------------------------------------------
    # TRAIN FINAL MODEL
    # -----------------------------------------------------

    final_results = train_final_model(
        X=X,
        y=y,
        best_params=tuning_results["best_params"],
        n_folds=5,
        seed=DEFAULT_SEED,
        applicant_ids=applicant_ids,
        final_n_estimators=tuning_results["final_n_estimators"],
    )

    # -----------------------------------------------------
    # SAVE FINAL METRICS
    # -----------------------------------------------------

    metrics_path = REPORTS_DIR / "tuned_model_metrics.json"

    save_json(
        final_results["oof_metrics"],
        metrics_path,
    )

    # -----------------------------------------------------
    # SAVE BEST MODEL INFORMATION
    # -----------------------------------------------------

    best_model_info = {
        "model_name": "LightGBM_Tuned",
        "best_model_path": final_results["model_path"],
        "metadata_path": final_results["metadata_path"],
        "run_id": final_results["run_id"],
        "roc_auc": final_results["oof_metrics"]["roc_auc"],
        "ks": final_results["oof_metrics"]["ks"],
        "average_precision": final_results["oof_metrics"]["average_precision"],
        "final_n_estimators": final_results["final_n_estimators"],
    }

    save_json(
        best_model_info,
        MODELS_DIR / "best_tuned_model_info.json",
    )

    # -----------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------

    print("\n" + "=" * 65)

    print("OPTUNA TUNING PIPELINE COMPLETED")

    print("=" * 65)

    print(f"Best Optuna ROC-AUC: {tuning_results['best_auc']:.6f}")

    print("Final OOF ROC-AUC: " f"{final_results['oof_metrics']['roc_auc']:.6f}")

    print(f"Final estimators: {final_results['final_n_estimators']}")

    print(f"Final model: {final_results['model_path']}")

    print(f"Metadata: {final_results['metadata_path']}")

    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":

    main()
