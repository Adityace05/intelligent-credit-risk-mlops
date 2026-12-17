"""
Optuna hyperparameter tuning for LightGBM Credit Risk Model.

Features:
    - Bayesian hyperparameter optimization using TPE
    - Stratified K-Fold cross-validation
    - Median pruning
    - Early stopping
    - MLflow experiment tracking
    - Out-of-fold predictions
    - Final model persistence
    - Feature metadata persistence
    - Training reports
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
import numpy as np
import optuna
import pandas as pd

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

MLFLOW_EXPERIMENT = "credit-risk-default"


# =========================================================
# DIRECTORY MANAGEMENT
# =========================================================


def ensure_directories() -> None:
    """Create required output directories."""

    for directory in [
        MODELS_DIR,
        REPORTS_DIR,
        OOF_DIR,
        MLFLOW_TRACKING_DIR,
    ]:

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

    return value


def save_json(
    data: dict | list,
    path: Path,
) -> None:
    """Save JSON safely using a temporary file."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with open(
        temporary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            make_json_serializable(data),
            file,
            indent=4,
            allow_nan=False,
        )

    temporary_path.replace(path)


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


# =========================================================
# INPUT VALIDATION
# =========================================================


def validate_training_inputs(
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int,
) -> np.ndarray:
    """Validate features, target and cross-validation settings."""

    if not isinstance(X, pd.DataFrame):

        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:

        raise ValueError("Feature matrix cannot be empty.")

    if X.columns.duplicated().any():

        raise ValueError("Feature matrix contains duplicate columns.")

    y = np.asarray(y)

    if y.ndim != 1:

        raise ValueError("Target must be one-dimensional.")

    if len(X) != len(y):

        raise ValueError("Feature and target lengths do not match.")

    if not np.isin(y, [0, 1]).all():

        raise ValueError("Target must contain only binary labels 0 and 1.")

    y = y.astype(np.int32)

    if n_folds < 2:

        raise ValueError("At least two folds are required.")

    class_counts = np.bincount(
        y,
        minlength=2,
    )

    if class_counts.min() < n_folds:

        raise ValueError(
            "Each target class must contain at least "
            f"{n_folds} samples. Found: {class_counts.tolist()}"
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
# CATEGORICAL FEATURE HANDLING
# =========================================================


def prepare_lightgbm_features(
    X: pd.DataFrame,
) -> pd.DataFrame:
    """
    Prepare categorical features for LightGBM.

    Missing categories are preserved as missing values.
    Existing pandas categorical columns retain their
    category vocabulary.
    """

    X = X.copy()

    categorical_columns = get_categorical_columns(X)

    for column in categorical_columns:

        values = X[column].astype("string").fillna(MISSING_CATEGORY).astype(str)

        if isinstance(
            X[column].dtype,
            pd.CategoricalDtype,
        ):

            categories = list(X[column].cat.categories.astype(str))

            if MISSING_CATEGORY not in categories:

                categories.append(MISSING_CATEGORY)

            X[column] = pd.Categorical(
                values,
                categories=categories,
            )

        else:

            X[column] = values.astype("category")

    return X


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

    Returns:
        Mean validation ROC-AUC across folds.
    """

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    # -----------------------------------------------------
    # Hyperparameter search space
    # -----------------------------------------------------

    params = {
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
        "n_estimators": 1500,
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": -1,
        "is_unbalance": True,
    }

    # -----------------------------------------------------
    # Cross-validation
    # -----------------------------------------------------

    skf = StratifiedKFold(
        n_splits=n_folds,
        shuffle=True,
        random_state=seed,
    )

    fold_aucs = []

    X = prepare_lightgbm_features(X)

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(X, y),
        start=1,
    ):

        X_train = X.iloc[train_idx]

        X_val = X.iloc[val_idx]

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
                    stopping_rounds=50,
                    verbose=False,
                )
            ],
        )

        probabilities = model.predict_proba(X_val)[:, 1]

        metrics = evaluate_model(
            y_val,
            probabilities,
        )

        auc = metrics["roc_auc"]

        if auc is None or not np.isfinite(auc):

            raise RuntimeError(f"Invalid ROC-AUC in fold {fold}.")

        fold_aucs.append(float(auc))

        # Report after each fold so Optuna can prune
        # unpromising trials earlier.
        running_mean = float(np.mean(fold_aucs))

        trial.report(
            running_mean,
            step=fold,
        )

        if trial.should_prune():

            raise optuna.TrialPruned()

    return float(np.mean(fold_aucs))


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

    Args:
        X: Training features.
        y: Binary target.
        n_trials: Maximum number of trials.
        n_folds: Cross-validation folds.
        timeout_min: Maximum tuning time in minutes.
        seed: Random seed.

    Returns:
        Dictionary containing the best parameters and score.
    """

    if n_trials < 1:

        raise ValueError("n_trials must be at least 1.")

    if timeout_min <= 0:

        raise ValueError("timeout_min must be greater than zero.")

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    print("\n" + "=" * 65)
    print("OPTUNA HYPERPARAMETER TUNING - LIGHTGBM")
    print("=" * 65)

    print(
        f"Trials: {n_trials} | "
        f"Folds: {n_folds} | "
        f"Timeout: {timeout_min} minutes"
    )

    # -----------------------------------------------------
    # Sampler and pruner
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # Trial callback
    # -----------------------------------------------------

    def trial_callback(
        current_study: optuna.Study,
        trial: optuna.Trial,
    ) -> None:

        elapsed_minutes = (time.time() - start_time) / 60

        if trial.value is None:

            score = "Pruned/Failed"

        else:

            score = f"{trial.value:.5f}"

        if current_study.best_trial is not None:

            best_score = f"{current_study.best_value:.5f}"

        else:

            best_score = "N/A"

        print(
            f"[{elapsed_minutes:.1f} min] "
            f"Trial {trial.number + 1}/{n_trials} | "
            f"Score: {score} | "
            f"Best: {best_score}"
        )

    # -----------------------------------------------------
    # Run optimization
    # -----------------------------------------------------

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

    if not completed_trials:

        raise RuntimeError(
            "Optuna did not complete any successful trials. "
            "Check the training data and LightGBM configuration."
        )

    best_trial = study.best_trial

    result = {
        "best_auc": float(best_trial.value),
        "best_params": best_trial.params,
        "best_trial": int(best_trial.number),
        "n_trials_completed": len(completed_trials),
        "n_trials_pruned": sum(
            trial.state == optuna.trial.TrialState.PRUNED for trial in study.trials
        ),
        "n_trials_failed": sum(
            trial.state == optuna.trial.TrialState.FAIL for trial in study.trials
        ),
        "elapsed_min": float(elapsed_minutes),
        "seed": int(seed),
        "n_folds": int(n_folds),
    }

    print("\n" + "=" * 65)
    print("OPTUNA TUNING COMPLETED")
    print("=" * 65)

    print(f"Best ROC-AUC: {result['best_auc']:.6f}")

    print(f"Best trial: {result['best_trial']}")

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
    """Create metadata for the tuned LightGBM model."""

    categorical_columns = get_categorical_columns(X)

    category_vocabularies = {}

    for column in categorical_columns:

        if isinstance(
            X[column].dtype,
            pd.CategoricalDtype,
        ):

            vocabulary = [str(value) for value in X[column].cat.categories]

        else:

            vocabulary = sorted(X[column].dropna().astype(str).unique().tolist())

        if MISSING_CATEGORY not in vocabulary:

            vocabulary.append(MISSING_CATEGORY)

        category_vocabularies[column] = vocabulary

    defaults = get_feature_defaults(
        X,
        categorical_columns,
    )

    return {
        "metadata_version": "2.0",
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
) -> dict[str, Any]:
    """
    Train and evaluate the tuned LightGBM model using CV.

    Saves:
        - Best fold model
        - OOF predictions
        - Feature metadata
        - MLflow metrics

    Note:
        The saved model is the best-performing fold model.
    """

    y = validate_training_inputs(
        X,
        y,
        n_folds,
    )

    X = prepare_lightgbm_features(X)

    if applicant_ids is not None:

        applicant_ids = np.asarray(applicant_ids)

        if len(applicant_ids) != len(y):

            raise ValueError("Applicant ID count does not match training samples.")

        if pd.isna(applicant_ids).any():

            raise ValueError("Applicant IDs contain missing values.")

        if pd.Series(applicant_ids).duplicated().any():

            raise ValueError("Applicant IDs contain duplicates.")

    print("\n" + "=" * 65)
    print("TRAINING TUNED LIGHTGBM MODEL")
    print("=" * 65)

    # -----------------------------------------------------
    # Model configuration
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # MLflow configuration
    # -----------------------------------------------------

    ensure_directories()

    setup_mlflow()

    # -----------------------------------------------------
    # Cross-validation
    # -----------------------------------------------------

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

    fold_metrics = []

    fold_models = []

    training_start = time.time()

    with mlflow.start_run(run_name="LightGBM_Tuned") as run:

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
            "tuning",
            "optuna",
        )

        mlflow.log_param(
            "n_folds",
            n_folds,
        )

        mlflow.log_param(
            "random_seed",
            seed,
        )

        # -------------------------------------------------
        # Train each fold
        # -------------------------------------------------

        for fold, (train_idx, val_idx) in enumerate(
            skf.split(X, y),
            start=1,
        ):

            print(f"\nFold {fold}/{n_folds}")

            X_train = X.iloc[train_idx]

            X_val = X.iloc[val_idx]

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
                        stopping_rounds=100,
                        verbose=False,
                    ),
                    lgb.log_evaluation(period=300),
                ],
            )

            probabilities = model.predict_proba(X_val)[:, 1]

            oof_predictions[val_idx] = probabilities

            metrics = evaluate_model(
                y_val,
                probabilities,
            )

            if metrics["roc_auc"] is None:

                raise RuntimeError(f"ROC-AUC unavailable for fold {fold}.")

            fold_metrics.append(metrics)

            fold_models.append(model)

            print(
                f"Fold {fold} | "
                f"ROC-AUC: {metrics['roc_auc']:.6f} | "
                f"KS: {metrics['ks']:.6f}"
            )

            log_metrics_safely(
                metrics,
                prefix=f"fold_{fold}_",
            )

        # -------------------------------------------------
        # Validate OOF predictions
        # -------------------------------------------------

        if not np.all(np.isfinite(oof_predictions)):

            raise RuntimeError("OOF predictions contain missing or invalid values.")

        # -------------------------------------------------
        # Overall OOF evaluation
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

        elapsed_seconds = time.time() - training_start

        mlflow.log_metric(
            "training_time_min",
            elapsed_seconds / 60,
        )

        # -------------------------------------------------
        # Select best fold model
        # -------------------------------------------------

        fold_auc_scores = [metrics["roc_auc"] for metrics in fold_metrics]

        best_fold_idx = int(np.argmax(fold_auc_scores))

        best_model = fold_models[best_fold_idx]

        # -------------------------------------------------
        # Save model
        # -------------------------------------------------

        model_path = MODELS_DIR / "lightgbm_tuned_model.pkl"

        temporary_model_path = model_path.with_suffix(".tmp")

        joblib.dump(
            best_model,
            temporary_model_path,
            compress=3,
        )

        temporary_model_path.replace(model_path)

        logger.info(
            "Saved tuned model to %s",
            model_path,
        )

        # -------------------------------------------------
        # Save metadata
        # -------------------------------------------------

        metadata = build_tuned_metadata(
            X=X,
            best_params=best_params,
            seed=seed,
            best_auc=oof_metrics["roc_auc"],
        )

        metadata_path = MODELS_DIR / "lightgbm_tuned_metadata.json"

        save_json(
            metadata,
            metadata_path,
        )

        # -------------------------------------------------
        # Save OOF predictions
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

        temporary_oof_path = oof_path.with_suffix(".tmp.parquet")

        oof_data.to_parquet(
            temporary_oof_path,
            index=False,
        )

        temporary_oof_path.replace(oof_path)

        mlflow.log_artifact(
            str(oof_path),
            artifact_path="oof_predictions",
        )

        # -------------------------------------------------
        # Log model
        # -------------------------------------------------

        try:

            mlflow.lightgbm.log_model(
                best_model,
                artifact_path="model",
            )

        except Exception:

            logger.exception(
                "MLflow model logging failed. " "Local model was saved successfully."
            )

        run_id = run.info.run_id

    print("\n" + "=" * 65)
    print("TUNED MODEL TRAINING COMPLETED")
    print("=" * 65)

    print(f"Best fold: {best_fold_idx + 1}")

    print(f"OOF ROC-AUC: {oof_metrics['roc_auc']:.6f}")

    print(f"Model path: {model_path}")

    return {
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "run_id": run_id,
        "model_path": str(model_path),
        "metadata_path": str(metadata_path),
        "oof_path": str(oof_path),
        "best_fold": best_fold_idx + 1,
        "training_time_minutes": elapsed_seconds / 60,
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
    # Load dataset
    # -----------------------------------------------------

    df = load_features(FEATURES_PATH)

    applicant_ids = None

    if ID_COLUMN in df.columns:

        applicant_ids = df[ID_COLUMN].to_numpy()

    X, y = prepare_data(df)

    # -----------------------------------------------------
    # Run Optuna
    # -----------------------------------------------------

    tuning_results = tune_lgbm(
        X,
        y,
        n_trials=15,
        n_folds=3,
        timeout_min=20,
        seed=DEFAULT_SEED,
    )

    # -----------------------------------------------------
    # Save best parameters
    # -----------------------------------------------------

    tuning_results_path = REPORTS_DIR / "optuna_best_params.json"

    save_json(
        tuning_results,
        tuning_results_path,
    )

    print(f"\nSaved tuning results: {tuning_results_path}")

    # -----------------------------------------------------
    # Train final tuned model
    # -----------------------------------------------------

    final_results = train_final_model(
        X=X,
        y=y,
        best_params=tuning_results["best_params"],
        n_folds=5,
        seed=DEFAULT_SEED,
        applicant_ids=applicant_ids,
    )

    # -----------------------------------------------------
    # Save final metrics
    # -----------------------------------------------------

    metrics_path = REPORTS_DIR / "tuned_model_metrics.json"

    save_json(
        final_results["oof_metrics"],
        metrics_path,
    )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n" + "=" * 65)
    print("OPTUNA TUNING PIPELINE COMPLETED")
    print("=" * 65)

    print(f"Best Optuna ROC-AUC: {tuning_results['best_auc']:.6f}")

    print(f"Tuned model OOF ROC-AUC: " f"{final_results['oof_metrics']['roc_auc']:.6f}")

    print(f"Best model: {final_results['model_path']}")

    print(f"Metadata: {final_results['metadata_path']}")

    print(f"Metrics: {metrics_path}")


if __name__ == "__main__":
    main()
