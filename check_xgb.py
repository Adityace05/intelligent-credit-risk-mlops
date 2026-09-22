import pandas as pd
import numpy as np
import json
from pathlib import Path
from src.models.utils import evaluate_model, print_metrics

# Load OOF
lgb = pd.read_parquet("reports/oof/lightgbm_oof.parquet")
xgb = pd.read_parquet("reports/oof/xgboost_oof.parquet")

print("\n📊 Model Comparison:\n")

lgb_metrics = evaluate_model(lgb["y_true"].values, lgb["y_pred"].values)
xgb_metrics = evaluate_model(xgb["y_true"].values, xgb["y_pred"].values)

print("LightGBM:")
print_metrics(lgb_metrics)
print("\nXGBoost:")
print_metrics(xgb_metrics)

# Save comparison
comparison = [
    {"model": "LightGBM", **lgb_metrics},
    {"model": "XGBoost", **xgb_metrics},
]
Path("reports").mkdir(exist_ok=True)
with open("reports/model_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

print(f"\n💾 Saved: reports/model_comparison.json")