"""
Data loading and memory optimization module.

Supports loading the Home Credit dataset:
- application_train.csv
- application_test.csv
- Supplementary datasets

Provides memory-efficient DataFrame loading and validation.
"""

from __future__ import annotations

import logging
import time

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


DEFAULT_CONFIG_PATH = Path("configs/config.yaml")

MAX_CATEGORICAL_UNIQUES = 100

REQUIRED_CONFIG_SECTIONS = (
    "paths",
    "data",
)

REQUIRED_PATH_KEYS = (
    "raw",
    "features",
)


# ============================================================
# CONFIGURATION
# ============================================================


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Load and validate project configuration from YAML.

    Parameters
    ----------
    config_path:
        Path to config.yaml.

    Returns
    -------
    dict
        Validated project configuration.
    """

    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {config_path.resolve()}"
        )

    if not config_path.is_file():
        raise ValueError(f"Expected a configuration file: {config_path}")

    try:
        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = yaml.safe_load(file)

    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("Configuration file must contain a YAML dictionary.")

    # --------------------------------------------------------
    # Validate top-level sections
    # --------------------------------------------------------

    for section in REQUIRED_CONFIG_SECTIONS:

        if section not in config:
            raise KeyError(f"Missing '{section}' section in configuration.")

    if not isinstance(config["paths"], dict):
        raise TypeError("Configuration section 'paths' must be a dictionary.")

    if not isinstance(config["data"], dict):
        raise TypeError("Configuration section 'data' must be a dictionary.")

    if not isinstance(config["paths"].get("data"), dict):
        raise KeyError("Configuration must define paths.data.")

    data_paths = config["paths"]["data"]

    for key in REQUIRED_PATH_KEYS:

        if key not in data_paths:
            raise KeyError(f"Configuration must define paths.data.{key}.")

    # --------------------------------------------------------
    # Validate dataset configuration
    # --------------------------------------------------------

    for key in ("train_file", "test_file"):

        if key not in config["data"]:
            raise KeyError(f"Configuration must define data.{key}.")

        if not isinstance(config["data"][key], str):
            raise TypeError(f"data.{key} must be a string.")

    supplementary = config["data"].get(
        "supplementary",
        {},
    )

    if not isinstance(supplementary, dict):
        raise TypeError("data.supplementary must be a dictionary.")

    for name, filename in supplementary.items():

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Invalid filename for supplementary dataset '{name}'.")

    logger.info(
        "Configuration loaded successfully from %s",
        config_path.resolve(),
    )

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
    Log DataFrame memory usage.
    """

    memory_mb = get_memory_usage(df)

    logger.info(
        "%s memory usage: %.2f MB",
        name,
        memory_mb,
    )


# ============================================================
# NUMERIC OPTIMIZATION
# ============================================================


def optimize_numeric_dtypes(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Downcast numeric columns to reduce memory usage.

    Integer columns are downcast only when their values
    fit safely inside the target integer dtype.

    Floating-point columns are converted to float32 only
    when the conversion remains finite.

    Note:
        float32 conversion can introduce small precision
        differences compared with float64.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    for column in df.columns:

        dtype = df[column].dtype

        # ----------------------------------------------------
        # Skip booleans and non-numeric columns
        # ----------------------------------------------------

        if pd.api.types.is_bool_dtype(dtype) or not pd.api.types.is_numeric_dtype(
            dtype
        ):
            continue

        # ----------------------------------------------------
        # Integer optimization
        # ----------------------------------------------------

        if pd.api.types.is_integer_dtype(dtype):

            minimum = df[column].min()

            maximum = df[column].max()

            if pd.isna(minimum) or pd.isna(maximum):
                continue

            target_dtypes = (
                np.int8,
                np.int16,
                np.int32,
            )

            for target_dtype in target_dtypes:

                limits = np.iinfo(target_dtype)

                if minimum >= limits.min and maximum <= limits.max:

                    df[column] = df[column].astype(target_dtype)

                    break

        # ----------------------------------------------------
        # Floating-point optimization
        # ----------------------------------------------------

        elif pd.api.types.is_float_dtype(dtype):

            minimum = df[column].min()

            maximum = df[column].max()

            if pd.isna(minimum) or pd.isna(maximum):
                continue

            float32_limit = np.finfo(np.float32).max

            if minimum < -float32_limit or maximum > float32_limit:
                continue

            # Check whether conversion produces infinities.
            converted = df[column].astype(np.float32)

            if np.isinf(converted.to_numpy()).any():
                continue

            df[column] = converted

    return df


# ============================================================
# CATEGORICAL OPTIMIZATION
# ============================================================


def optimize_categorical_dtypes(
    df: pd.DataFrame,
    max_unique: int = MAX_CATEGORICAL_UNIQUES,
) -> pd.DataFrame:
    """
    Convert low-cardinality object/string columns to category.

    High-cardinality columns remain unchanged.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if max_unique < 1:
        raise ValueError("max_unique must be at least 1.")

    object_columns = df.select_dtypes(include=["object", "string"]).columns

    for column in object_columns:

        unique_count = df[column].nunique(dropna=True)

        if unique_count == 0:
            continue

        if unique_count <= max_unique:

            df[column] = df[column].astype("category")

    return df


# ============================================================
# COMPLETE MEMORY OPTIMIZATION
# ============================================================


def optimize_dataframe(
    df: pd.DataFrame,
    categorical_max_unique: int = MAX_CATEGORICAL_UNIQUES,
) -> pd.DataFrame:
    """
    Apply numeric and categorical memory optimization.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    optimize_numeric_dtypes(df)

    optimize_categorical_dtypes(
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

    logger.info(
        "Memory optimization: %.2f MB -> %.2f MB (%.2f%% reduction)",
        start_memory,
        end_memory,
        reduction,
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

    Parameters
    ----------
    path:
        CSV file path.

    optimize:
        Whether to optimize memory usage.

    Returns
    -------
    pd.DataFrame
        Loaded DataFrame.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.resolve()}")

    if not path.is_file():
        raise ValueError(f"Expected a file but received a directory: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected a CSV file but received: {path.name}")

    logger.info(
        "Loading dataset: %s",
        path.name,
    )

    start_time = time.time()

    try:

        # Default to low_memory=False to avoid mixed-type
        # inference warnings across CSV chunks.
        read_csv_kwargs.setdefault(
            "low_memory",
            False,
        )

        df = pd.read_csv(
            path,
            **read_csv_kwargs,
        )

    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset is empty: {path}") from exc

    except pd.errors.ParserError as exc:
        raise ValueError(f"Unable to parse CSV file: {path}") from exc

    except UnicodeDecodeError as exc:
        raise ValueError(f"Unable to decode CSV file: {path}") from exc

    if df.empty:
        raise ValueError(f"Dataset contains no rows: {path}")

    if df.columns.duplicated().any():

        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate columns found in {path.name}: {duplicates}")

    if optimize:

        reduce_memory(df)

    elapsed = time.time() - start_time

    memory_mb = get_memory_usage(df)

    logger.info(
        "Loaded %s | Shape: %s | Memory: %.2f MB | Time: %.2fs",
        path.name,
        df.shape,
        memory_mb,
        elapsed,
    )

    return df


# ============================================================
# PATH RESOLUTION
# ============================================================


def _get_raw_directory(
    config: dict[str, Any],
) -> Path:
    """
    Resolve the raw data directory.
    """

    try:

        raw_dir = config["paths"]["data"]["raw"]

    except (KeyError, TypeError) as exc:

        raise KeyError("Missing paths.data.raw in configuration.") from exc

    if not raw_dir:
        raise ValueError("paths.data.raw cannot be empty.")

    return Path(raw_dir)


def _resolve_dataset_path(
    filename: str,
    config: dict[str, Any],
) -> Path:
    """
    Resolve a dataset filename relative to raw directory.

    Absolute paths are supported.
    """

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Dataset filename must be a non-empty string.")

    filename = Path(filename)

    if filename.is_absolute():
        return filename

    return _get_raw_directory(config) / filename


# ============================================================
# CONFIGURATION HELPER
# ============================================================


def _get_config(
    config: Optional[dict[str, Any]],
) -> dict[str, Any]:
    """
    Return supplied configuration or load the default.
    """

    if config is None:
        config = load_config()

    if not isinstance(config, dict):
        raise TypeError("Configuration must be a dictionary.")

    if "data" not in config:
        raise KeyError("Configuration is missing the data section.")

    return config


# ============================================================
# MAIN DATASET LOADERS
# ============================================================


def load_train(
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load application_train.csv.
    """

    config = _get_config(config)

    filename = config["data"].get("train_file")

    if not filename:
        raise KeyError("Configuration must define data.train_file.")

    path = _resolve_dataset_path(
        filename,
        config,
    )

    logger.info("Loading training dataset.")

    df = load_csv(path)

    required_columns = {
        "SK_ID_CURR",
        "TARGET",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Training dataset is missing columns: {sorted(missing)}")

    if df["SK_ID_CURR"].isna().any():
        raise ValueError("Training dataset contains missing SK_ID_CURR values.")

    if df["SK_ID_CURR"].duplicated().any():
        raise ValueError("Training dataset contains duplicate SK_ID_CURR values.")

    if df["TARGET"].isna().any():
        raise ValueError("Training dataset contains missing TARGET values.")

    return df


def load_test(
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load application_test.csv.
    """

    config = _get_config(config)

    filename = config["data"].get("test_file")

    if not filename:
        raise KeyError("Configuration must define data.test_file.")

    path = _resolve_dataset_path(
        filename,
        config,
    )

    logger.info("Loading test dataset.")

    df = load_csv(path)

    if "SK_ID_CURR" not in df.columns:
        raise ValueError("Test dataset does not contain SK_ID_CURR.")

    if "TARGET" in df.columns:
        raise ValueError("Test dataset unexpectedly contains TARGET column.")

    if df["SK_ID_CURR"].isna().any():
        raise ValueError("Test dataset contains missing SK_ID_CURR values.")

    if df["SK_ID_CURR"].duplicated().any():
        raise ValueError("Test dataset contains duplicate SK_ID_CURR values.")

    return df


def load_supplementary(
    name: str,
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load a supplementary dataset.

    Supported names are defined in config.yaml.
    """

    config = _get_config(config)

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

    logger.info(
        "Loading supplementary table: %s",
        name,
    )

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

    config = _get_config(config)

    logger.info("Starting Home Credit dataset loading.")

    start_time = time.time()

    data: dict[str, pd.DataFrame] = {}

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

    # --------------------------------------------------------
    # Loading summary
    # --------------------------------------------------------

    summary_rows = []

    for name, df in data.items():

        summary_rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": df.shape[1],
                "memory_mb": get_memory_usage(df),
            }
        )

    summary = pd.DataFrame(summary_rows)

    logger.info(
        "\n%s",
        summary.to_string(index=False),
    )

    elapsed = time.time() - start_time

    logger.info(
        "All datasets loaded successfully in %.2f seconds.",
        elapsed,
    )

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


def main() -> None:
    """
    Load all datasets and display a summary.
    """

    datasets = load_all()

    print("\nAll datasets loaded successfully.")

    for name, df in datasets.items():

        print(
            f"{name:30s} | "
            f"Shape: {df.shape} | "
            f"Memory: {get_memory_usage(df):.2f} MB"
        )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    main()
