"""Baseline LightGBM model with 5-fold CV"""
import pandas as pd
import numpy as np
import lightgbm as lgb
import time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from src.models.utils import evaluate_model, print_metrics


def load_features(path: str = "data/features/train_features.parquet"):
    """Load engineered features"""
    print(f"📂 Loading {path}...")
    df = pd.read_parquet(path)
    print(f"   Shape: {df.shape}")
    return df


def prepare_data(df: pd.DataFrame, target_col: str = "TARGET"):
    """Split into X, y; drop ID"""
    drop_cols = [target_col, "SK_ID_CURR"]
    y = df[target_col].values
    X = df.drop(columns=drop_cols)
    print(f"   X shape: {X.shape}")
    print(f"   y shape: {y.shape}  (positive rate: {y.mean():.2%})")
    return X, y


def train_baseline_cv(X: pd.DataFrame, y: np.ndarray,
                       n_folds: int = 5, seed: int = 42):
    """Train LightGBM with 5-fold stratified CV"""
    print(f"\n🎯 Training LightGBM with {n_folds}-fold CV...")
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    fold_metrics = []
    models = []
    
    # LightGBM params
    params = {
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
        "verbose": -1,
        "is_unbalance": True,   # Handle class imbalance
    }
    
    t0 = time.time()
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        print(f"\n--- Fold {fold}/{n_folds} ---")
        
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=100),
            ],
        )
        
        # Predictions
        val_pred = model.predict_proba(X_val)[:, 1]
        oof_preds[val_idx] = val_pred
        
        # Metrics
        metrics = evaluate_model(y_val, val_pred)
        fold_metrics.append(metrics)
        
        print(f"   Fold {fold} AUC: {metrics['roc_auc']:.4f}  |  "
              f"KS: {metrics['ks_statistic']:.4f}  |  "
              f"Best iter: {model.best_iteration_}")
        
        models.append(model)
    
    elapsed = time.time() - t0
    
    # Overall OOF metrics
    print(f"\n{'='*60}")
    print(f"📊 Overall OOF Performance (Time: {elapsed/60:.1f} min)")
    print(f"{'='*60}")
    
    oof_metrics = evaluate_model(y, oof_preds)
    print_metrics(oof_metrics)
    
    # CV summary
    aucs = [m["roc_auc"] for m in fold_metrics]
    print(f"\n📈 Per-fold AUC: mean={np.mean(aucs):.4f}, std={np.std(aucs):.4f}")
    
    return models, oof_preds, oof_metrics


def main():
    print("\n" + "="*60)
    print("🚀 BASELINE LIGHTGBM — CREDIT RISK")
    print("="*60)
    
    # Load
    df = load_features()
    
    # Quick test with 50K rows (for speed, remove for full run)
    # df = df.sample(50000, random_state=42)
    # print(f"   Subsampled for testing: {df.shape}")
    
    # Prepare
    X, y = prepare_data(df)
    
    # Train
    models, oof_preds, metrics = train_baseline_cv(X, y)
    
    # Save OOF
    Path("reports").mkdir(exist_ok=True)
    oof_df = pd.DataFrame({
        "SK_ID_CURR": df["SK_ID_CURR"].values,
        "y_true": y,
        "y_pred": oof_preds,
    })
    oof_df.to_parquet("reports/oof_predictions.parquet", index=False)
    print(f"\n💾 OOF predictions saved: reports/oof_predictions.parquet")
    
    # Save metrics
    import json
    with open("reports/baseline_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"💾 Metrics saved: reports/baseline_metrics.json")
    
    print(f"\n🎉 Baseline complete! ROC-AUC = {metrics['roc_auc']:.4f}")
    
    return models, metrics


if __name__ == "__main__":
    main()