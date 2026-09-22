"""Export feature metadata for serving (column names + medians)"""
import pandas as pd
import json
from pathlib import Path

print("📊 Exporting feature metadata...\n")

# Load training data
train_df = pd.read_parquet("data/features/train_features.parquet")
print(f"   Train shape: {train_df.shape}")

# Feature columns
feature_columns = [c for c in train_df.columns if c not in ["TARGET", "SK_ID_CURR"]]
print(f"   Feature columns: {len(feature_columns)}")

# Compute medians
medians = {}
for col in feature_columns:
    try:
        val = train_df[col].median()
        if pd.isna(val):
            val = 0.0
        medians[col] = float(val)
    except Exception:
        medians[col] = 0.0

# Save metadata
metadata = {
    "feature_columns": feature_columns,
    "feature_defaults": medians,
    "n_features": len(feature_columns),
    "model_roc_auc": 0.7862,
    "model_ks": 0.4331,
}

# Ensure models dir exists
Path("models").mkdir(exist_ok=True)

with open("models/feature_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

# Check size
import os
size_kb = os.path.getsize("models/feature_metadata.json") / 1024
print(f"\n✅ Saved: models/feature_metadata.json")
print(f"   Size: {size_kb:.1f} KB  (vs 122 MB parquet!)")
print(f"   Features: {metadata['n_features']}")