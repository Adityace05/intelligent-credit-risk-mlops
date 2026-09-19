"""Data loading module for Home Credit dataset"""
import pandas as pd
import numpy as np
import yaml
import time
from pathlib import Path
from typing import Optional


def load_config(config_path: str = "configs/config.yaml") -> dict:
    """Load project config"""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def reduce_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reduce DataFrame memory usage by downcasting dtypes.
    Float64 -> float32, int64 -> smallest possible int type.
    Skips categorical columns (can't min/max on unordered categories).
    """
    start_mem = df.memory_usage(deep=True).sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtype

        # Skip categorical dtype — not ordered, can't min/max
        if isinstance(col_type, pd.CategoricalDtype):
            continue

        if col_type != object:
            c_min = df[col].min()
            c_max = df[col].max()

            if str(col_type)[:3] == "int":
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                else:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)
        else:
            # Object column: convert to category if few unique values
            n_unique = df[col].nunique()
            if n_unique < 100:
                df[col] = df[col].astype("category")

    end_mem = df.memory_usage(deep=True).sum() / 1024**2
    reduction = 100 * (start_mem - end_mem) / start_mem

    print(f"   Memory: {start_mem:.1f} MB → {end_mem:.1f} MB ({reduction:.1f}% reduction)")
    return df


def load_train(config: Optional[dict] = None) -> pd.DataFrame:
    """Load application_train.csv"""
    if config is None:
        config = load_config()

    path = Path(config["paths"]["data"]["raw"]) / config["data"]["train_file"]
    print(f"📂 Loading {path.name}...")

    t0 = time.time()
    df = pd.read_csv(path)
    print(f"   Loaded in {time.time() - t0:.1f}s — shape: {df.shape}")
    df = reduce_memory(df)

    return df


def load_test(config: Optional[dict] = None) -> pd.DataFrame:
    """Load application_test.csv"""
    if config is None:
        config = load_config()

    path = Path(config["paths"]["data"]["raw"]) / config["data"]["test_file"]
    print(f"📂 Loading {path.name}...")

    t0 = time.time()
    df = pd.read_csv(path)
    print(f"   Loaded in {time.time() - t0:.1f}s — shape: {df.shape}")
    df = reduce_memory(df)

    return df


def load_supplementary(name: str, config: Optional[dict] = None) -> pd.DataFrame:
    """
    Load a supplementary table.
    name: 'bureau', 'bureau_balance', 'previous_application', 
          'pos_cash_balance', 'installments_payments', 'credit_card_balance'
    """
    if config is None:
        config = load_config()

    files = config["data"]["supplementary"]
    if name not in files:
        raise ValueError(f"Unknown table: {name}. Available: {list(files.keys())}")

    path = Path(config["paths"]["data"]["raw"]) / files[name]
    print(f"📂 Loading {path.name}...")

    t0 = time.time()
    df = pd.read_csv(path)
    print(f"   Loaded in {time.time() - t0:.1f}s — shape: {df.shape}")
    df = reduce_memory(df)

    return df


def load_all(config: Optional[dict] = None) -> dict:
    """Load all tables"""
    if config is None:
        config = load_config()

    print("=" * 60)
    print("📊 LOADING ALL HOME CREDIT TABLES")
    print("=" * 60)

    data = {}
    data["train"] = load_train(config)
    data["test"] = load_test(config)

    for name in config["data"]["supplementary"].keys():
        print(f"\n--- {name} ---")
        data[name] = load_supplementary(name, config)

    print("\n" + "=" * 60)
    print("✅ All tables loaded!")
    print("=" * 60)

    for name, df in data.items():
        print(f"   {name:30s} → {df.shape}")

    return data


if __name__ == "__main__":
    data = load_all()