"""Optuna hyperparameter tuning for LightGBM"""

import pandas as pd
import numpy as np
import optuna
import lightgbm as lgb
import mlflow
import json
import time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

from src.models.utils import evaluate_model, print_metrics
from src.models.train import load_features, prepare_data

# Suppress Optuna verbose logs
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective(
    trial: optuna.Trial,
    X: pd.DataFrame,
    y: np.ndarray,
    n_folds: int = 3,
    seed: int = 42,
) -> float:
    """
    Optuna objective function — returns mean ROC-AUC across folds.
    Uses 3-fold CV for speed (instead of 5).
    """
    # Suggest hyperparameters
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 127),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 1.0),
        "n_estimators": 1500,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
        "is_unbalance": True,
    }

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        val_pred = model.predict_proba(X_val)[:, 1]
        auc = evaluate_model(y_val, val_pred)["roc_auc"]
        aucs.append(auc)

    mean_auc = float(np.mean(aucs))

    # Report to Optuna (for pruning)
    trial.report(mean_auc, step=0)
    if trial.should_prune():
        raise optuna.TrialPruned()

    return mean_auc


def tune_lgbm(
    X: pd.DataFrame,
    y: np.ndarray,
    n_trials: int = 30,
    n_folds: int = 3,
    timeout_min: int = 45,
) -> dict:
    """
    Run Optuna tuning for LightGBM.

    Args:
        n_trials: number of trials
        n_folds: CV folds per trial (3 for speed)
        timeout_min: max time in minutes
    """
    print(f"\n{'='*60}")
    print(f"🎯 Optuna Tuning — LightGBM")
    print(f"   Trials: {n_trials}, Folds: {n_folds}, Timeout: {timeout_min} min")
    print(f"{'='*60}\n")

    # Pruner: stop bad trials early
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=0,
    )

    study = optuna.create_study(
        direction="maximize",
        study_name="lgbm_credit_risk",
        pruner=pruner,
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    t0 = time.time()
    timeout_seconds = timeout_min * 60

    def callback(study, trial):
        elapsed = (time.time() - t0) / 60
        print(
            f"   [{elapsed:.1f}m] Trial {trial.number + 1}/{n_trials}: "
            f"AUC={trial.value:.4f}  |  Best={study.best_value:.4f}"
        )

    study.optimize(
        lambda trial: objective(trial, X, y, n_folds=n_folds),
        n_trials=n_trials,
        timeout=timeout_seconds,
        callbacks=[callback],
        show_progress_bar=False,
    )

    elapsed = time.time() - t0

    print(f"\n{'='*60}")
    print(f"🏆 OPTUNA COMPLETE")
    print(f"{'='*60}")
    print(f"   Best AUC: {study.best_value:.4f}")
    print(f"   Best trial: #{study.best_trial.number}")
    print(f"   Total time: {elapsed/60:.1f} minutes")
    print(f"\n   Best params:")
    for k, v in study.best_params.items():
        print(f"     {k}: {v}")

    return {
        "best_auc": float(study.best_value),
        "best_params": study.best_params,
        "best_trial": study.best_trial.number,
        "n_trials_completed": len(study.trials),
        "elapsed_min": elapsed / 60,
    }


def train_final_model(
    X: pd.DataFrame, y: np.ndarray, best_params: dict, n_folds: int = 5, seed: int = 42
) -> dict:
    """Train final model with best params using 5-fold CV"""
    print(f"\n{'='*60}")
    print(f"🎯 Training Final Model with Best Params (5-fold CV)")
    print(f"{'='*60}")

    # Merge params
    params = {
        "objective": "binary",
        "metric": "auc",
        "boosting_type": "gbdt",
        "n_estimators": 2000,
        "random_state": seed,
        "n_jobs": -1,
        "verbose": -1,
        "is_unbalance": True,
        **best_params,
    }

    # MLflow
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment("credit-risk-default")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(X))
    fold_metrics = []
    best_models = []

    with mlflow.start_run(run_name="LightGBM_Tuned") as run:
        for k, v in params.items():
            mlflow.log_param(k, v)
        mlflow.log_param("tuning", "optuna")
        mlflow.log_param("n_folds", n_folds)

        t0 = time.time()

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            print(f"\n--- Fold {fold}/{n_folds} ---")
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="auc",
                callbacks=[
                    lgb.early_stopping(100, verbose=False),
                    lgb.log_evaluation(period=300),
                ],
            )

            val_pred = model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_pred

            metrics = evaluate_model(y_val, val_pred)
            fold_metrics.append(metrics)
            best_models.append(model)

            print(
                f"   Fold {fold} AUC: {metrics['roc_auc']:.4f}  |  "
                f"KS: {metrics['ks_statistic']:.4f}"
            )

            mlflow.log_metric(f"fold_{fold}_auc", metrics["roc_auc"])

        elapsed = time.time() - t0

        # OOF overall
        oof_metrics = evaluate_model(y, oof_preds)
        print(f"\n{'='*60}")
        print(f"📊 TUNED LightGBM — Overall Performance")
        print(f"{'='*60}")
        print_metrics(oof_metrics)

        # Log to MLflow
        mlflow.log_metric("oof_roc_auc", oof_metrics["roc_auc"])
        mlflow.log_metric("oof_ks", oof_metrics["ks_statistic"])
        mlflow.log_metric("oof_f1", oof_metrics["f1"])
        mlflow.log_metric("oof_lift_10pct", oof_metrics["lift_at_10pct"])
        mlflow.log_metric("training_time_min", elapsed / 60)

        # Save best model
        best_idx = int(np.argmax([m["roc_auc"] for m in fold_metrics]))
        best_model = best_models[best_idx]

        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / "lightgbm_tuned_model.pkl"
        import joblib

        joblib.dump(best_model, model_path)
        print(f"\n💾 Saved: {model_path}")

        # Save OOF
        oof_dir = Path("reports/oof")
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / "lightgbm_tuned_oof.parquet"
        pd.DataFrame(
            {
                "SK_ID_CURR": pd.read_parquet("data/features/train_features.parquet")[
                    "SK_ID_CURR"
                ].values,
                "y_true": y,
                "y_pred": oof_preds,
            }
        ).to_parquet(oof_path, index=False)
        mlflow.log_artifact(str(oof_path))

        run_id = run.info.run_id
        print(f"✅ MLflow run_id: {run_id}")

    return {
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "run_id": run_id,
        "model_path": str(model_path),
    }


def main():
    print("\n" + "=" * 60)
    print("🚀 OPTUNA TUNING — LIGHTGBM CREDIT RISK")
    print("=" * 60)

    # Load
    df = load_features()
    X, y = prepare_data(df)

    # Tune
    tuning_results = tune_lgbm(
        X,
        y,
        n_trials=15,  # 15 trials
        n_folds=3,  # 3-fold for speed
        timeout_min=20,  # max 20 minutes
    )

    # Save tuning results
    Path("reports").mkdir(exist_ok=True)
    with open("reports/optuna_best_params.json", "w") as f:
        json.dump(tuning_results, f, indent=2)
    print(f"\n💾 Saved: reports/optuna_best_params.json")

    # Train final model with best params
    final_results = train_final_model(
        X,
        y,
        best_params=tuning_results["best_params"],
        n_folds=5,
    )

    # Save final results
    with open("reports/tuned_model_metrics.json", "w") as f:
        json.dump(final_results["oof_metrics"], f, indent=2)

    # ─── Summary ───
    print(f"\n{'='*60}")
    print(f"🎉 PHASE 3 TUNING COMPLETE")
    print(f"{'='*60}")
    print(f"   Baseline LightGBM:  0.7854")
    print(f"   Tuned LightGBM:     {final_results['oof_metrics']['roc_auc']:.4f}  ⭐")
    print(
        f"   Improvement:        +{final_results['oof_metrics']['roc_auc'] - 0.7854:.4f}"
    )
    print(f"   Model:              {final_results['model_path']}")


if __name__ == "__main__":
    main()
    