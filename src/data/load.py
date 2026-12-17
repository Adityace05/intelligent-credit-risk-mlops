"""
Data loading and memory optimization module.

Supports loading the Home Credit dataset:
- application_train.csv
- application_test.csv
- Supplementary datasets

Provides memory-efficient DataFrame loading.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd
import yaml

DEFAULT_CONFIG_PATH = Path("configs/config.yaml")

MAX_CATEGORICAL_UNIQUES = 100


# ============================================================
# CONFIGURATION
# ============================================================


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Load project configuration from YAML.

    Parameters
    ----------
    config_path:
        Path to config.yaml.

    Returns
    -------
    dict
        Project configuration.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path.resolve()}"
        )

    try:
        with config_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML dictionary.")

    required_sections = ["paths", "data"]

    for section in required_sections:
        if section not in config:
            raise KeyError(f"Missing '{section}' section in configuration.")

    if "raw" not in config["paths"].get("data", {}):
        raise KeyError("Configuration must define paths.data.raw.")

    if "train_file" not in config["data"]:
        raise KeyError("Configuration must define data.train_file.")

    if "test_file" not in config["data"]:
        raise KeyError("Configuration must define data.test_file.")

    return config


# ============================================================
# MEMORY UTILITIES
# ============================================================


def get_memory_usage(
    df: pd.DataFrame,
) -> float:
    """
    Return DataFrame memory usage in MB.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    return float(df.memory_usage(deep=True).sum() / (1024**2))


def log_memory_usage(
    df: pd.DataFrame,
    name: str = "DataFrame",
) -> None:
    """
    Print DataFrame memory usage.
    """

    memory_mb = get_memory_usage(df)

    print(f"   {name} memory usage: {memory_mb:.2f} MB")


def optimize_numeric_dtypes(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Downcast numeric columns to reduce memory usage.

    Preserves missing values and avoids converting
    floating-point columns into integer columns.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    for column in df.columns:

        dtype = df[column].dtype

        # Skip boolean and non-numeric columns.
        if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(
            dtype
        ):
            continue

        if pd.api.types.is_integer_dtype(dtype):

            minimum = df[column].min()
            maximum = df[column].max()

            if pd.isna(minimum) or pd.isna(maximum):
                continue

            for target_dtype in (
                np.int8,
                np.int16,
                np.int32,
            ):

                limits = np.iinfo(target_dtype)

                if minimum >= limits.min and maximum <= limits.max:

                    df[column] = df[column].astype(target_dtype)

                    break

        elif pd.api.types.is_float_dtype(dtype):

            # float16 can lose too much precision.
            # Use float32 where the values are safely representable.
            minimum = df[column].min()
            maximum = df[column].max()

            if pd.isna(minimum) or pd.isna(maximum):
                continue

            limits = np.finfo(np.float32)

            if minimum >= -limits.max and maximum <= limits.max:

                df[column] = df[column].astype(np.float32)

    return df


def optimize_categorical_dtypes(
    df: pd.DataFrame,
    max_unique: int = MAX_CATEGORICAL_UNIQUES,
) -> pd.DataFrame:
    """
    Convert low-cardinality object/string columns to category.

    High-cardinality text columns are left unchanged.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if max_unique < 1:
        raise ValueError("max_unique must be at least 1.")

    for column in df.select_dtypes(include=["object", "string"]).columns:

        unique_count = df[column].nunique(dropna=True)

        if unique_count <= max_unique:

            df[column] = df[column].astype("category")

    return df


def optimize_dataframe(
    df: pd.DataFrame,
    categorical_max_unique: int = MAX_CATEGORICAL_UNIQUES,
) -> pd.DataFrame:
    """
    Apply numeric and categorical memory optimization.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    df = optimize_numeric_dtypes(df)

    df = optimize_categorical_dtypes(
        df,
        max_unique=categorical_max_unique,
    )

    return df


def reduce_memory(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Backward-compatible memory optimization function.

    Existing project modules use this function.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    start_memory = get_memory_usage(df)

    optimize_dataframe(df)

    end_memory = get_memory_usage(df)

    reduction = (
        (start_memory - end_memory) / start_memory * 100 if start_memory > 0 else 0.0
    )

    print(
        f"   Memory: {start_memory:.2f} MB -> "
        f"{end_memory:.2f} MB "
        f"({reduction:.2f}% reduction)"
    )

    return df


# ============================================================
# CSV LOADING
# ============================================================


def load_csv(
    path: str | Path,
    optimize: bool = True,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """
    Load a CSV file with optional memory optimization.

    Additional keyword arguments are passed to pandas.read_csv.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    if not path.is_file():
        raise ValueError(f"Expected a file but received a directory: {path}")

    print(f"Loading {path.name}...")

    start_time = time.time()

    try:
        df = pd.read_csv(
            path,
            **read_csv_kwargs,
        )

    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset is empty: {path}") from exc

    except pd.errors.ParserError as exc:
        raise ValueError(f"Unable to parse CSV file: {path}") from exc

    if df.empty:
        raise ValueError(f"Dataset contains no rows: {path}")

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate columns found in {path.name}: {duplicates}")

    if optimize:
        reduce_memory(df)

    elapsed = time.time() - start_time

    print(f"   Loaded in {elapsed:.2f}s | " f"Shape: {df.shape}")

    return df


# ============================================================
# PATH RESOLUTION
# ============================================================


def _get_raw_directory(
    config: dict[str, Any],
) -> Path:
    """Resolve the raw data directory."""

    try:
        raw_dir = config["paths"]["data"]["raw"]

    except (KeyError, TypeError) as exc:
        raise KeyError("Missing paths.data.raw in configuration.") from exc

    return Path(raw_dir)


def _resolve_dataset_path(
    filename: str,
    config: dict[str, Any],
) -> Path:
    """Resolve a dataset filename relative to raw directory."""

    if not filename:
        raise ValueError("Dataset filename cannot be empty.")

    filename = Path(filename)

    if filename.is_absolute():
        return filename

    return _get_raw_directory(config) / filename


# ============================================================
# MAIN DATASET LOADERS
# ============================================================


def load_train(
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load application_train.csv.
    """

    if config is None:
        config = load_config()

    filename = config["data"]["train_file"]

    path = _resolve_dataset_path(
        filename,
        config,
    )

    print("\nLoading training dataset...")

    df = load_csv(path)

    if "TARGET" not in df.columns:
        raise ValueError("Training dataset does not contain TARGET column.")

    if "SK_ID_CURR" not in df.columns:
        raise ValueError("Training dataset does not contain SK_ID_CURR.")

    return df


def load_test(
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load application_test.csv.
    """

    if config is None:
        config = load_config()

    filename = config["data"]["test_file"]

    path = _resolve_dataset_path(
        filename,
        config,
    )

    print("\nLoading test dataset...")

    df = load_csv(path)

    if "SK_ID_CURR" not in df.columns:
        raise ValueError("Test dataset does not contain SK_ID_CURR.")

    if "TARGET" in df.columns:
        raise ValueError("Test dataset unexpectedly contains TARGET column.")

    return df


def load_supplementary(
    name: str,
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load a supplementary dataset.

    Supported names are defined in config.yaml.
    """

    if config is None:
        config = load_config()

    supplementary = config["data"].get(
        "supplementary",
        {},
    )

    if name not in supplementary:
        raise ValueError(
            f"Unknown supplementary table: '{name}'. "
            f"Available tables: {list(supplementary.keys())}"
        )

    path = _resolve_dataset_path(
        supplementary[name],
        config,
    )

    print(f"\nLoading supplementary table: {name}")

    return load_csv(path)


# ============================================================
# LOAD ALL DATASETS
# ============================================================


def load_all(
    config: Optional[dict[str, Any]] = None,
) -> dict[str, pd.DataFrame]:
    """
    Load all Home Credit datasets.

    Returns a dictionary containing train, test,
    and all supplementary datasets.
    """

    if config is None:
        config = load_config()

    print("=" * 65)
    print("LOADING HOME CREDIT DATASETS")
    print("=" * 65)

    data = {}

    data["train"] = load_train(config)

    data["test"] = load_test(config)

    supplementary = config["data"].get(
        "supplementary",
        {},
    )

    for name in supplementary:

        data[name] = load_supplementary(
            name,
            config,
        )

    print("\n" + "=" * 65)
    print("DATA LOADING SUMMARY")
    print("=" * 65)

    for name, df in data.items():

        print(
            f"{name:30s} | "
            f"Shape: {str(df.shape):18s} | "
            f"Memory: {get_memory_usage(df):.2f} MB"
        )

    print("=" * 65)

    return data


# ============================================================
# BACKWARD COMPATIBILITY
# ============================================================


def load_home_credit_dataset(
    config: Optional[dict[str, Any]] = None,
) -> dict[str, pd.DataFrame]:
    """
    Backward-compatible alias for loading all datasets.
    """

    return load_all(config)


# ============================================================
# CLI ENTRY POINT
# ============================================================

if __name__ == "__main__":

    datasets = load_all()

    print("\nAll datasets loaded successfully.")
