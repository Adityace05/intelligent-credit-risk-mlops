"""
Multi-model training with MLflow tracking.
Trains LightGBM, XGBoost, CatBoost with 5-fold CV.
"""
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import time
import json
import joblib
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from src.models.utils import evaluate_model, print_metrics
from src.data.load import load_config


def load_features(path: str = "data/features/train_features.parquet"):
    """Load features"""
    print(f"📂 Loading {path}...")
    df = pd.read_parquet(path)
    print(f"   Shape: {df.shape}")
    return df


def prepare_data(df: pd.DataFrame, target_col: str = "TARGET"):
    """Prepare X, y"""
    drop_cols = [target_col, "SK_ID_CURR"]
    y = df[target_col].values
    X = df.drop(columns=drop_cols)
    print(f"   X shape: {X.shape}, positive rate: {y.mean():.2%}")
    return X, y


# ─── Model definitions ───
def get_lgbm_params():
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
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
        "is_unbalance": True,
    }


def get_xgb_params():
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
        "random_state": 42,
        "n_jobs": -1,
        "scale_pos_weight": 3,
        "tree_method": "hist",
        "enable_categorical": True,        # 🔥 supports pandas category
        "early_stopping_rounds": 50,        # 🔥 in constructor (not fit)
    }


def get_catboost_params():
    return {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "random_seed": 42,
        "eval_metric": "AUC",
        "loss_function": "Logloss",
        "verbose": False,
        "auto_class_weights": "Balanced",
        "thread_count": -1,
        "early_stopping_rounds": 50,        # 🔥 NEW
    }


# ─── Training functions ───
def train_lgbm(X_train, y_train, X_val, y_val):
    """Train LightGBM — handles category natively"""
    model = lgb.LGBMClassifier(**get_lgbm_params())
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(50, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )
    return model


def train_xgb(X_train, y_train, X_val, y_val):
    """Train XGBoost — with categorical support via constructor param"""
    model = xgb.XGBClassifier(**get_xgb_params())
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def train_catboost(X_train, y_train, X_val, y_val):
    """Train CatBoost — convert category dtype to string + specify cat_features"""
    X_train_cb = X_train.copy()
    X_val_cb = X_val.copy()

    # CatBoost needs categorical as string, not pandas category
    cat_cols = X_train_cb.select_dtypes(include=["category"]).columns.tolist()
    for col in cat_cols:
        X_train_cb[col] = X_train_cb[col].astype(str)
        X_val_cb[col] = X_val_cb[col].astype(str)

    model = CatBoostClassifier(**get_catboost_params())
    model.fit(
        X_train_cb, y_train,
        eval_set=(X_val_cb, y_val),
        cat_features=cat_cols,
        use_best_model=True,
    )
    return model


MODEL_TRAINERS = {
    "LightGBM": train_lgbm,
    "XGBoost": train_xgb,
    "CatBoost": train_catboost,
}


# ─── Main training with CV + MLflow ───
def train_model_cv(model_name: str, X: pd.DataFrame, y: np.ndarray,
                    n_folds: int = 5, seed: int = 42,
                    mlflow_exp: str = "credit-risk-default"):
    """
    Train a model with 5-fold CV and MLflow tracking.
    """
    print(f"\n{'='*60}")
    print(f"🎯 Training {model_name} with {n_folds}-fold CV")
    print(f"{'='*60}")

    # Setup MLflow
    mlflow.set_tracking_uri("mlruns")
    mlflow.set_experiment(mlflow_exp)

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof_preds = np.zeros(len(X))
    fold_metrics = []
    best_models = []

    with mlflow.start_run(run_name=model_name) as run:
        # Log params
        if model_name == "LightGBM":
            params = get_lgbm_params()
        elif model_name == "XGBoost":
            params = get_xgb_params()
        else:
            params = get_catboost_params()

        for k, v in params.items():
            mlflow.log_param(k, v)
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("n_folds", n_folds)
        mlflow.log_param("n_features", X.shape[1])

        t0 = time.time()

        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
            print(f"\n--- Fold {fold}/{n_folds} ---")
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            # Train
            trainer = MODEL_TRAINERS[model_name]
            model = trainer(X_train, y_train, X_val, y_val)

            # Predict — CatBoost needs category→string conversion in predict too
            if model_name == "CatBoost":
                X_val_pred = X_val.copy()
                cat_cols = X_val_pred.select_dtypes(include=["category"]).columns.tolist()
                for col in cat_cols:
                    X_val_pred[col] = X_val_pred[col].astype(str)
                val_pred = model.predict_proba(X_val_pred)[:, 1]
            else:
                val_pred = model.predict_proba(X_val)[:, 1]

            oof_preds[val_idx] = val_pred

            # Metrics
            metrics = evaluate_model(y_val, val_pred)
            fold_metrics.append(metrics)
            best_models.append(model)

            print(f"   Fold {fold} AUC: {metrics['roc_auc']:.4f}  |  KS: {metrics['ks_statistic']:.4f}")

            # Log fold metrics
            mlflow.log_metric(f"fold_{fold}_auc", metrics["roc_auc"])
            mlflow.log_metric(f"fold_{fold}_ks", metrics["ks_statistic"])

        elapsed = time.time() - t0

        # OOF overall metrics
        print(f"\n{'='*60}")
        print(f"📊 Overall {model_name} Performance")
        print(f"{'='*60}")
        oof_metrics = evaluate_model(y, oof_preds)
        print_metrics(oof_metrics)

        # Log overall metrics
        mlflow.log_metric("oof_roc_auc", oof_metrics["roc_auc"])
        mlflow.log_metric("oof_avg_precision", oof_metrics["avg_precision"])
        mlflow.log_metric("oof_ks", oof_metrics["ks_statistic"])
        mlflow.log_metric("oof_f1", oof_metrics["f1"])
        mlflow.log_metric("oof_precision", oof_metrics["precision"])
        mlflow.log_metric("oof_recall", oof_metrics["recall"])
        mlflow.log_metric("oof_lift_10pct", oof_metrics["lift_at_10pct"])
        mlflow.log_metric("oof_lift_20pct", oof_metrics["lift_at_20pct"])
        mlflow.log_metric("training_time_min", elapsed / 60)

        # Save OOF
        oof_dir = Path("reports/oof")
        oof_dir.mkdir(parents=True, exist_ok=True)
        oof_path = oof_dir / f"{model_name.lower()}_oof.parquet"
        pd.DataFrame({
            "SK_ID_CURR": pd.read_parquet("data/features/train_features.parquet")["SK_ID_CURR"].values,
            "y_true": y,
            "y_pred": oof_preds,
        }).to_parquet(oof_path, index=False)
        mlflow.log_artifact(str(oof_path))

        # Save best fold model
        best_fold_idx = int(np.argmax([m["roc_auc"] for m in fold_metrics]))
        best_model = best_models[best_fold_idx]

        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / f"{model_name.lower()}_model.pkl"
        joblib.dump(best_model, model_path)
        print(f"\n💾 Saved best fold model: {model_path}")

        # Log model to MLflow (skip for CatBoost — custom sklearn wrapper issue)
        try:
            if model_name != "CatBoost":
                mlflow.sklearn.log_model(best_model, "model")
            else:
                mlflow.catboost.log_model(best_model, "model")
        except Exception as e:
            print(f"⚠️ Could not log model to MLflow: {e}")

        run_id = run.info.run_id
        print(f"✅ MLflow run_id: {run_id}")

    return {
        "model_name": model_name,
        "run_id": run_id,
        "oof_metrics": oof_metrics,
        "fold_metrics": fold_metrics,
        "best_model_path": str(model_path),
    }


def main():
    """Train all 3 models"""
    print("\n" + "="*60)
    print("🚀 MULTI-MODEL TRAINING — CREDIT RISK")
    print("="*60)

    # Load
    df = load_features()
    X, y = prepare_data(df)

    # Train models
    models_to_train = ["LightGBM", "XGBoost", "CatBoost"]
    results = []

    for model_name in models_to_train:
        result = train_model_cv(model_name, X, y)
        results.append(result)

    # ─── Compare & Select Best ───
    print("\n" + "="*70)
    print("📊 MODEL COMPARISON")
    print("="*70)
    print(f"{'Model':<15} {'ROC-AUC':<12} {'KS':<12} {'F1':<12} {'Lift@10%':<12}")
    print("-"*70)

    sorted_results = sorted(results, key=lambda x: x["oof_metrics"]["roc_auc"], reverse=True)

    for r in sorted_results:
        m = r["oof_metrics"]
        print(f"{r['model_name']:<15} {m['roc_auc']:<12.4f} {m['ks_statistic']:<12.4f} "
              f"{m['f1']:<12.4f} {m['lift_at_10pct']:<12.2f}")

    best = sorted_results[0]
    print(f"\n🏆 BEST MODEL: {best['model_name']} (ROC-AUC = {best['oof_metrics']['roc_auc']:.4f})")

    # Save comparison
    comparison = [
        {"model": r["model_name"], "run_id": r["run_id"], **r["oof_metrics"]}
        for r in results
    ]
    with open("reports/model_comparison.json", "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"💾 Saved: reports/model_comparison.json")

    # Save best model info
    with open("models/best_model_info.json", "w") as f:
        json.dump({
            "model_name": best["model_name"],
            "run_id": best["run_id"],
            "roc_auc": best["oof_metrics"]["roc_auc"],
            "ks": best["oof_metrics"]["ks_statistic"],
            "lift_10pct": best["oof_metrics"]["lift_at_10pct"],
        }, f, indent=2)
    print(f"💾 Saved: models/best_model_info.json")


if __name__ == "__main__":
    main()