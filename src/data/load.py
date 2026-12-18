"""
Data Loading and Memory Optimization
====================================

Responsibilities:
    - Load and validate project configuration.
    - Resolve dataset paths consistently.
    - Load Home Credit CSV datasets.
    - Optimize DataFrame memory usage.
    - Validate training, test and supplementary datasets.
    - Provide backward-compatible loading utilities.

Project:
    Intelligent Credit Risk MLOps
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


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

MAX_CATEGORICAL_UNIQUES = 100

REQUIRED_CONFIG_SECTIONS = (
    "paths",
    "data",
)

REQUIRED_DATA_PATHS = (
    "raw",
    "features",
)


# ============================================================
# 2. CONFIGURATION VALIDATION
# ============================================================


def _validate_config_structure(
    config: dict[str, Any],
) -> None:
    """
    Validate essential project configuration fields.
    """

    for section in REQUIRED_CONFIG_SECTIONS:

        if section not in config:
            raise KeyError(f"Missing required configuration section: '{section}'.")

    if not isinstance(config["paths"], dict):
        raise TypeError("'paths' must be a dictionary.")

    if not isinstance(config["data"], dict):
        raise TypeError("'data' must be a dictionary.")

    data_paths = config["paths"].get("data")

    if not isinstance(data_paths, dict):
        raise TypeError("'paths.data' must be a dictionary.")

    for key in REQUIRED_DATA_PATHS:

        value = data_paths.get(key)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Configuration must define a valid paths.data.{key}.")

    data_config = config["data"]

    for key in ("train_file", "test_file"):

        value = data_config.get(key)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Configuration must define a valid data.{key}.")

    supplementary = data_config.get("supplementary", {})

    if not isinstance(supplementary, dict):
        raise TypeError("'data.supplementary' must be a dictionary.")

    for name, filename in supplementary.items():

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Supplementary dataset names must be non-empty strings.")

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError(f"Invalid filename for supplementary dataset '{name}'.")

    id_column = data_config.get("id_column", "SK_ID_CURR")

    target_column = data_config.get("target_column", "TARGET")

    if not isinstance(id_column, str) or not id_column.strip():
        raise ValueError("data.id_column must be a non-empty string.")

    if not isinstance(target_column, str) or not target_column.strip():
        raise ValueError("data.target_column must be a non-empty string.")


def load_config(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Load and validate project configuration.

    Relative configuration paths are resolved from the
    current working directory first, then the project root.
    """

    config_path = Path(config_path).expanduser()

    if not config_path.is_absolute():

        current_path = config_path

        if current_path.is_file():
            config_path = current_path.resolve()

        else:
            config_path = (PROJECT_ROOT / config_path).resolve()

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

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

    except OSError as exc:

        raise OSError(f"Unable to read configuration file: {config_path}") from exc

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML dictionary.")

    _validate_config_structure(config)

    logger.info(
        "Configuration loaded successfully: %s",
        config_path,
    )

    return config


# ============================================================
# 3. MEMORY UTILITIES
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
    Log DataFrame memory consumption.
    """

    logger.info(
        "%s memory usage: %.2f MB",
        name,
        get_memory_usage(df),
    )


# ============================================================
# 4. NUMERIC MEMORY OPTIMIZATION
# ============================================================


def _downcast_integer_column(
    series: pd.Series,
) -> pd.Series:
    """
    Safely downcast integer columns.

    Nullable integer columns are supported.

    Values are never converted to a smaller dtype if
    their range cannot be represented safely.
    """

    dtype = series.dtype

    if pd.api.types.is_unsigned_integer_dtype(dtype):

        candidates = (
            np.uint8,
            np.uint16,
            np.uint32,
            np.uint64,
        )

    else:

        candidates = (
            np.int8,
            np.int16,
            np.int32,
            np.int64,
        )

    minimum = series.min()
    maximum = series.max()

    if pd.isna(minimum) or pd.isna(maximum):
        return series

    for target_dtype in candidates:

        limits = np.iinfo(target_dtype)

        if minimum >= limits.min and maximum <= limits.max:

            try:
                return series.astype(target_dtype)

            except (TypeError, ValueError, OverflowError):
                continue

    return series


def _downcast_float_column(
    series: pd.Series,
) -> pd.Series:
    """
    Downcast float64 to float32 when values remain finite.

    Note:
        float32 has lower precision than float64.
        Small numerical differences are possible.
    """

    minimum = series.min()
    maximum = series.max()

    if pd.isna(minimum) or pd.isna(maximum):
        return series

    float32_limit = np.finfo(np.float32).max

    if minimum < -float32_limit or maximum > float32_limit:
        return series

    try:

        converted = series.astype(np.float32)

        if np.isinf(converted.to_numpy()).any():
            return series

        return converted

    except (TypeError, ValueError, OverflowError):
        return series


def optimize_numeric_dtypes(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Reduce memory consumption of numeric columns.

    Boolean columns are preserved.

    Integer columns are downcast according to their
    actual value ranges.

    Float columns are converted to float32 when safe
    with respect to finite numeric range.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    for column in df.columns:

        series = df[column]

        dtype = series.dtype

        if pd.api.types.is_bool_dtype(dtype):
            continue

        if pd.api.types.is_integer_dtype(dtype):

            df[column] = _downcast_integer_column(series)

        elif pd.api.types.is_float_dtype(dtype):

            df[column] = _downcast_float_column(series)

    return df


# ============================================================
# 5. CATEGORICAL MEMORY OPTIMIZATION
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
        raise ValueError("max_unique must be greater than or equal to 1.")

    object_columns = df.select_dtypes(include=["object", "string"]).columns

    for column in object_columns:

        unique_count = df[column].nunique(dropna=True)

        if unique_count == 0:
            continue

        if unique_count <= max_unique:

            df[column] = df[column].astype("category")

    return df


# ============================================================
# 6. COMPLETE MEMORY OPTIMIZATION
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

    initial_memory = get_memory_usage(df)

    optimize_dataframe(df)

    final_memory = get_memory_usage(df)

    reduction = (
        (initial_memory - final_memory) / initial_memory * 100
        if initial_memory > 0
        else 0.0
    )

    logger.info(
        "Memory optimization: %.2f MB -> %.2f MB " "(%.2f%% reduction)",
        initial_memory,
        final_memory,
        reduction,
    )

    return df


# ============================================================
# 7. CSV LOADING
# ============================================================


def load_csv(
    path: str | Path,
    optimize: bool = True,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    """
    Load a CSV dataset.

    Additional keyword arguments are forwarded to
    pandas.read_csv().
    """

    path = Path(path).expanduser()

    if not path.is_absolute():
        path = (PROJECT_ROOT / path).resolve()

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError(f"Expected CSV format, received: {path.name}")

    logger.info(
        "Loading dataset: %s",
        path.name,
    )

    start_time = time.perf_counter()

    try:

        if read_csv_kwargs.get("engine") != "python":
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

        raise ValueError(f"Unable to parse CSV dataset: {path}") from exc

    except UnicodeDecodeError as exc:

        raise ValueError(f"Unable to decode CSV dataset: {path}") from exc

    except OSError as exc:

        raise OSError(f"Unable to read dataset: {path}") from exc

    if df.empty:
        raise ValueError(f"Dataset contains no rows: {path}")

    if len(df.columns) == 0:
        raise ValueError(f"Dataset contains no columns: {path}")

    if df.columns.duplicated().any():

        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate columns found: {duplicates}")

    if optimize:
        reduce_memory(df)

    elapsed = time.perf_counter() - start_time

    logger.info(
        "Dataset loaded | Name=%s | Shape=%s | " "Memory=%.2f MB | Time=%.2fs",
        path.name,
        df.shape,
        get_memory_usage(df),
        elapsed,
    )

    return df


# ============================================================
# 8. PATH RESOLUTION
# ============================================================


def _resolve_project_path(
    path: str | Path,
) -> Path:
    """
    Resolve a path relative to the project root.

    Absolute paths are preserved.
    """

    path = Path(path).expanduser()

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def _get_raw_directory(
    config: dict[str, Any],
) -> Path:
    """
    Resolve configured raw data directory.
    """

    try:

        raw_dir = config["paths"]["data"]["raw"]

    except (KeyError, TypeError) as exc:

        raise KeyError("Missing paths.data.raw in configuration.") from exc

    if not isinstance(raw_dir, str) or not raw_dir.strip():
        raise ValueError("paths.data.raw must be a non-empty string.")

    return _resolve_project_path(raw_dir)


def _resolve_dataset_path(
    filename: str,
    config: dict[str, Any],
) -> Path:
    """
    Resolve dataset filename relative to the raw data directory.

    Absolute dataset paths are also supported.
    """

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Dataset filename must be a non-empty string.")

    filename = Path(filename).expanduser()

    if filename.is_absolute():
        return filename.resolve()

    return (_get_raw_directory(config) / filename).resolve()


# ============================================================
# 9. CONFIGURATION HELPER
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

    if not isinstance(config.get("data"), dict):
        raise KeyError("Configuration must contain a valid data section.")

    if not isinstance(config.get("paths"), dict):
        raise KeyError("Configuration must contain a valid paths section.")

    return config


def _get_id_column(
    config: dict[str, Any],
) -> str:
    """
    Get configured application identifier column.
    """

    return config["data"].get(
        "id_column",
        "SK_ID_CURR",
    )


def _get_target_column(
    config: dict[str, Any],
) -> str:
    """
    Get configured target column.
    """

    return config["data"].get(
        "target_column",
        "TARGET",
    )


# ============================================================
# 10. APPLICATION DATA VALIDATION
# ============================================================


def _validate_identifier(
    df: pd.DataFrame,
    id_column: str,
    dataset_name: str,
) -> None:
    """
    Validate application identifier.
    """

    if id_column not in df.columns:
        raise ValueError(f"{dataset_name} is missing identifier column '{id_column}'.")

    if df[id_column].isna().any():
        raise ValueError(f"{dataset_name} contains missing {id_column} values.")

    if df[id_column].duplicated().any():

        duplicate_count = int(df[id_column].duplicated().sum())

        raise ValueError(
            f"{dataset_name} contains {duplicate_count} "
            f"duplicate {id_column} values."
        )


def _validate_target(
    df: pd.DataFrame,
    target_column: str,
    dataset_name: str,
    config: dict[str, Any],
) -> None:
    """
    Validate binary classification target.
    """

    if target_column not in df.columns:
        raise ValueError(f"{dataset_name} is missing target column '{target_column}'.")

    target = df[target_column]

    if target.isna().any():
        raise ValueError(f"{dataset_name} contains missing target values.")

    if not pd.api.types.is_numeric_dtype(target):
        raise TypeError(f"{target_column} must contain numeric binary labels.")

    if not np.isfinite(target.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"{target_column} contains infinite or invalid values.")

    expected_classes = config.get(
        "data_validation",
        {},
    ).get(
        "target_classes",
        [0, 1],
    )

    observed_classes = set(target.unique().tolist())

    invalid_classes = observed_classes - set(expected_classes)

    if invalid_classes:
        raise ValueError(
            f"Unexpected target classes: {sorted(invalid_classes)}. "
            f"Expected classes: {expected_classes}."
        )

    if len(observed_classes) < 2:
        logger.warning(
            "%s contains only one target class.",
            dataset_name,
        )


# ============================================================
# 11. MAIN DATASET LOADERS
# ============================================================


def load_train(
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load and validate application training dataset.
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

    id_column = _get_id_column(config)

    target_column = _get_target_column(config)

    _validate_identifier(
        df,
        id_column,
        "Training dataset",
    )

    _validate_target(
        df,
        target_column,
        "Training dataset",
        config,
    )

    logger.info(
        "Training dataset validation successful | Rows=%d | Columns=%d",
        len(df),
        df.shape[1],
    )

    return df


def load_test(
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load and validate application test dataset.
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

    id_column = _get_id_column(config)

    target_column = _get_target_column(config)

    _validate_identifier(
        df,
        id_column,
        "Test dataset",
    )

    if target_column in df.columns:
        raise ValueError(f"Test dataset unexpectedly contains '{target_column}'.")

    logger.info(
        "Test dataset validation successful | Rows=%d | Columns=%d",
        len(df),
        df.shape[1],
    )

    return df


def load_supplementary(
    name: str,
    config: Optional[dict[str, Any]] = None,
) -> pd.DataFrame:
    """
    Load a supplementary Home Credit dataset.

    Supported names are defined in config.yaml.
    """

    config = _get_config(config)

    supplementary = config["data"].get(
        "supplementary",
        {},
    )

    if name not in supplementary:

        raise ValueError(
            f"Unknown supplementary dataset: '{name}'. "
            f"Available datasets: {list(supplementary.keys())}"
        )

    path = _resolve_dataset_path(
        supplementary[name],
        config,
    )

    logger.info(
        "Loading supplementary dataset: %s",
        name,
    )

    return load_csv(path)


# ============================================================
# 12. LOAD ALL DATASETS
# ============================================================


def load_all(
    config: Optional[dict[str, Any]] = None,
) -> dict[str, pd.DataFrame]:
    """
    Load all configured Home Credit datasets.

    Returns:
        Dictionary containing:
            train
            test
            bureau
            bureau_balance
            previous_application
            pos_cash_balance
            installments_payments
            credit_card_balance
    """

    config = _get_config(config)

    logger.info("Starting complete dataset loading.")

    start_time = time.perf_counter()

    datasets: dict[str, pd.DataFrame] = {}

    datasets["train"] = load_train(config)

    datasets["test"] = load_test(config)

    supplementary = config["data"].get(
        "supplementary",
        {},
    )

    for name in supplementary:

        datasets[name] = load_supplementary(
            name,
            config,
        )

    # --------------------------------------------------------
    # Dataset summary
    # --------------------------------------------------------

    summary_rows = []

    for name, df in datasets.items():

        summary_rows.append(
            {
                "dataset": name,
                "rows": len(df),
                "columns": df.shape[1],
                "memory_mb": round(
                    get_memory_usage(df),
                    2,
                ),
            }
        )

    summary = pd.DataFrame(summary_rows)

    logger.info(
        "\nDataset loading summary:\n%s",
        summary.to_string(index=False),
    )

    elapsed = time.perf_counter() - start_time

    logger.info(
        "All datasets loaded successfully in %.2f seconds.",
        elapsed,
    )

    return datasets


# ============================================================
# 13. BACKWARD COMPATIBILITY
# ============================================================


def load_home_credit_dataset(
    config: Optional[dict[str, Any]] = None,
) -> dict[str, pd.DataFrame]:
    """
    Backward-compatible alias for load_all().
    """

    return load_all(config)


# ============================================================
# 14. COMMAND-LINE ENTRY POINT
# ============================================================


def main() -> None:
    """
    Load all datasets and print their summary.
    """

    datasets = load_all()

    print("\nAll datasets loaded successfully.\n")

    for name, df in datasets.items():

        print(
            f"{name:30s} | "
            f"Shape: {df.shape} | "
            f"Memory: {get_memory_usage(df):.2f} MB"
        )


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | " "%(name)s | %(message)s"),
    )

    main()
