import pandas as pd
from pathlib import Path

print("\n🔍 Verifying feature parquets...\n")

# Train
train_path = Path("data/features/train_features.parquet")
df_train = pd.read_parquet(train_path)
print(f"✅ Train shape: {df_train.shape}")
print(f"   Memory: {df_train.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
print(f"   Target column: {'TARGET' in df_train.columns}")
print(f"   Default rate: {df_train['TARGET'].mean()*100:.2f}%")
print(f"   NaN columns: {df_train.isnull().any().sum()}")
print(f"   Dtypes: {dict(df_train.dtypes.value_counts())}")

# Test
test_path = Path("data/features/test_features.parquet")
df_test = pd.read_parquet(test_path)
print(f"\n✅ Test shape: {df_test.shape}")
print(f"   Memory: {df_test.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
print(f"   TARGET column: {'TARGET' in df_test.columns}  (should be False)")

# Feature count
feature_cols = [c for c in df_train.columns if c != "TARGET" and c != "SK_ID_CURR"]
print(f"\n📊 Total features (excluding ID & target): {len(feature_cols)}")

# Sample some engineered features
sample_features = [
    "CREDIT_INCOME_RATIO", "EXT_SOURCE_MEAN", "AGE_YEARS",
    "BUREAU_LOAN_COUNT", "PREV_APPROVAL_RATE",
    "INST_LATE_RATIO", "CC_UTILIZATION_MEAN",
]
print("\n🔍 Sample engineered features:")
for col in sample_features:
    if col in df_train.columns:
        print(f"   {col}: mean={df_train[col].mean():.4f}, non-null={df_train[col].notna().mean():.2%}")