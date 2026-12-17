"""
Export canonical feature metadata for model serving.

Responsibilities:
    1. Identify the selected model.
    2. Resolve its model-specific metadata.
    3. Validate the metadata contract.
    4. Export models/feature_metadata.json.

Supports:
    - LightGBM
    - Tuned LightGBM
    - XGBoost
    - CatBoost
"""

from __future__ import annotations

import argparse
import json
import logging

from pathlib import Path
from typing import Any

# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

BEST_MODEL_INFO_FILES = [
    "best_model_info.json",
    "best_tuned_model_info.json",
]

OUTPUT_METADATA = "feature_metadata.json"

MISSING_CATEGORY = "__MISSING__"

MODEL_METADATA_CANDIDATES = {
    "xgboost": [
        "xgboost_metadata.json",
    ],
    "lightgbm": [
        "lightgbm_metadata.json",
        "lightgbm_tuned_metadata.json",
    ],
    "catboost": [
        "catboost_metadata.json",
    ],
}


MODEL_ALIASES = {
    "xgb": "xgboost",
    "xgboostclassifier": "xgboost",
    "lgb": "lightgbm",
    "lgbm": "lightgbm",
    "lightgbmclassifier": "lightgbm",
    "lightgbm_tuned": "lightgbm",
    "lightgbmtuned": "lightgbm",
    "tuned_lightgbm": "lightgbm",
    "cat": "catboost",
    "catboostclassifier": "catboost",
}


# =========================================================
# LOGGING CONFIGURATION
# =========================================================


def setup_logging() -> None:
    """Configure application logging."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# =========================================================
# JSON UTILITIES
# =========================================================


def load_json(
    path: Path,
) -> dict[str, Any]:
    """Load and validate a JSON object."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    if not path.is_file():
        raise ValueError(f"Expected a file, received: {path}")

    try:
        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}.")

    return data


def save_json(
    data: dict[str, Any],
    path: Path,
) -> None:
    """Save JSON atomically."""

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(path.suffix + ".tmp")

    try:
        with temporary_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                ensure_ascii=False,
                allow_nan=False,
            )

        temporary_path.replace(path)

    except Exception:

        if temporary_path.exists():
            temporary_path.unlink()

        raise


# =========================================================
# MODEL NAME NORMALIZATION
# =========================================================


def normalize_model_name(
    model_name: str,
) -> str:
    """Normalize model names for metadata file lookup."""

    if not isinstance(model_name, str):
        raise TypeError("Model name must be a string.")

    normalized = model_name.strip().lower().replace(" ", "_").replace("-", "_")

    normalized = MODEL_ALIASES.get(
        normalized,
        normalized,
    )

    if normalized not in MODEL_METADATA_CANDIDATES:
        raise ValueError(
            f"Unsupported model name: '{model_name}'. "
            f"Supported models: "
            f"{list(MODEL_METADATA_CANDIDATES)}"
        )

    return normalized


# =========================================================
# BEST MODEL INFORMATION
# =========================================================


def resolve_best_model_info(
    models_dir: Path,
) -> tuple[dict[str, Any], Path]:
    """Find the available best-model information file."""

    for filename in BEST_MODEL_INFO_FILES:

        path = models_dir / filename

        if path.is_file():

            logger.info(
                "Using model selection file: %s",
                path,
            )

            return load_json(path), path

    expected = [str(models_dir / filename) for filename in BEST_MODEL_INFO_FILES]

    raise FileNotFoundError(
        "No model selection file was found. " f"Expected one of: {expected}"
    )


def get_selected_model(
    best_model_info: dict[str, Any],
) -> str:
    """
    Extract the selected model name.

    Supports multiple best_model_info structures.
    """

    possible_keys = (
        "model_name",
        "best_model",
        "model",
        "selected_model",
        "best_model_name",
    )

    for key in possible_keys:

        value = best_model_info.get(key)

        if isinstance(value, str) and value.strip():

            return normalize_model_name(value)

        if isinstance(value, dict):

            nested_name = (
                value.get("model_name") or value.get("name") or value.get("model")
            )

            if isinstance(nested_name, str) and nested_name.strip():

                return normalize_model_name(nested_name)

    raise ValueError(
        "Could not determine the selected model. " f"Expected one of: {possible_keys}"
    )


# =========================================================
# METADATA FILE RESOLUTION
# =========================================================


def resolve_model_metadata_path(
    models_dir: Path,
    model_name: str,
    best_model_info: dict[str, Any],
) -> Path:
    """
    Resolve the metadata file for the selected model.

    Priority:
        1. Explicit metadata path in model selection file.
        2. Known metadata filenames for the selected model.
    """

    models_dir = Path(models_dir).resolve()

    possible_path_keys = (
        "metadata_path",
        "model_metadata_path",
    )

    # -----------------------------------------------------
    # Explicit metadata path
    # -----------------------------------------------------

    for key in possible_path_keys:

        value = best_model_info.get(key)

        if not isinstance(value, str) or not value.strip():
            continue

        candidate = Path(value)

        if not candidate.is_absolute():
            candidate = PROJECT_ROOT / candidate

        candidate = candidate.resolve()

        if candidate.is_file():

            logger.info(
                "Using recorded metadata path: %s",
                candidate,
            )

            return candidate

        logger.warning(
            "Recorded metadata file does not exist: %s",
            candidate,
        )

    # -----------------------------------------------------
    # Known metadata filenames
    # -----------------------------------------------------

    filenames = MODEL_METADATA_CANDIDATES.get(model_name)

    if not filenames:
        raise ValueError(f"No metadata filenames configured for '{model_name}'.")

    for filename in filenames:

        candidate = models_dir / filename

        if candidate.is_file():

            logger.info(
                "Resolved metadata file: %s",
                candidate,
            )

            return candidate

    expected_files = [str(models_dir / filename) for filename in filenames]

    raise FileNotFoundError(
        f"Metadata for '{model_name}' was not found. "
        f"Expected one of: {expected_files}"
    )


# =========================================================
# METADATA VALIDATION
# =========================================================


def validate_metadata(
    metadata: dict[str, Any],
) -> None:
    """Validate the metadata contract required by the serving API."""

    if not isinstance(metadata, dict):
        raise TypeError("Model metadata must be a dictionary.")

    required_keys = [
        "feature_columns",
        "categorical_columns",
        "category_vocabularies",
        "feature_defaults",
    ]

    missing_keys = [key for key in required_keys if key not in metadata]

    if missing_keys:
        raise ValueError(f"Model metadata is incomplete. Missing keys: {missing_keys}")

    # -----------------------------------------------------
    # Feature columns
    # -----------------------------------------------------

    feature_columns = metadata["feature_columns"]

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("feature_columns must be a non-empty list.")

    if not all(
        isinstance(column, str) and column.strip() for column in feature_columns
    ):
        raise ValueError("Feature names must be non-empty strings.")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate feature names found.")

    # -----------------------------------------------------
    # Categorical columns
    # -----------------------------------------------------

    categorical_columns = metadata["categorical_columns"]

    if not isinstance(categorical_columns, list):
        raise ValueError("categorical_columns must be a list.")

    if not all(isinstance(column, str) for column in categorical_columns):
        raise ValueError("Categorical feature names must be strings.")

    if len(categorical_columns) != len(set(categorical_columns)):
        raise ValueError("Duplicate categorical feature names found.")

    # -----------------------------------------------------
    # Category vocabularies
    # -----------------------------------------------------

    category_vocabularies = metadata["category_vocabularies"]

    if not isinstance(category_vocabularies, dict):
        raise ValueError("category_vocabularies must be a dictionary.")

    # -----------------------------------------------------
    # Feature defaults
    # -----------------------------------------------------

    feature_defaults = metadata["feature_defaults"]

    if not isinstance(feature_defaults, dict):
        raise ValueError("feature_defaults must be a dictionary.")

    # -----------------------------------------------------
    # Cross-field validation
    # -----------------------------------------------------

    feature_set = set(feature_columns)

    categorical_set = set(categorical_columns)

    unknown_categorical = categorical_set - feature_set

    if unknown_categorical:
        raise ValueError(
            "Categorical columns are not present in feature_columns: "
            f"{sorted(unknown_categorical)}"
        )

    missing_defaults = feature_set - set(feature_defaults)

    if missing_defaults:
        raise ValueError(
            "Missing defaults for features: " f"{sorted(missing_defaults)[:20]}"
        )

    missing_vocabularies = categorical_set - set(category_vocabularies)

    if missing_vocabularies:
        raise ValueError(
            "Missing category vocabularies for: " f"{sorted(missing_vocabularies)}"
        )

    # -----------------------------------------------------
    # Validate categorical vocabularies
    # -----------------------------------------------------

    for column in categorical_columns:

        vocabulary = category_vocabularies[column]

        if not isinstance(vocabulary, list) or not vocabulary:
            raise ValueError(f"Invalid category vocabulary for '{column}'.")

        if not all(isinstance(category, str) for category in vocabulary):
            raise ValueError(f"Categories for '{column}' must be strings.")

        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError(f"Duplicate categories found for '{column}'.")

        default_value = feature_defaults[column]

        if not isinstance(default_value, str):
            raise ValueError(f"Default category for '{column}' must be a string.")

        if default_value not in vocabulary:
            raise ValueError(
                f"Default category '{default_value}' for '{column}' "
                "is not present in its vocabulary."
            )

    # -----------------------------------------------------
    # Optional feature count validation
    # -----------------------------------------------------

    declared_feature_count = metadata.get("n_features")

    if declared_feature_count is not None:

        if not isinstance(declared_feature_count, int) or declared_feature_count != len(
            feature_columns
        ):
            raise ValueError("n_features does not match feature_columns.")

    logger.info(
        "Metadata validation successful: " "%d features, %d categorical.",
        len(feature_columns),
        len(categorical_columns),
    )


# =========================================================
# CANONICAL METADATA
# =========================================================


def build_canonical_metadata(
    model_metadata: dict[str, Any],
    best_model_info: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """Build canonical metadata consumed by the serving API."""

    validate_metadata(model_metadata)

    canonical = {
        "metadata_version": "2.0",
        "model_name": model_metadata.get(
            "model_name",
            model_name,
        ),
        "selected_model": model_name,
        "feature_columns": model_metadata["feature_columns"],
        "categorical_columns": model_metadata["categorical_columns"],
        "category_vocabularies": model_metadata["category_vocabularies"],
        "feature_defaults": model_metadata["feature_defaults"],
        "n_features": len(model_metadata["feature_columns"]),
        "n_training_samples": model_metadata.get("n_training_samples"),
        "random_seed": model_metadata.get(
            "random_seed",
            42,
        ),
        "missing_category_token": model_metadata.get(
            "missing_category_token",
            MISSING_CATEGORY,
        ),
        "selection_metric": best_model_info.get(
            "selection_metric",
            "oof_roc_auc",
        ),
        "selection_score": (
            best_model_info.get("selection_score")
            if best_model_info.get("selection_score") is not None
            else best_model_info.get("roc_auc")
        ),
        "model_path": best_model_info.get("best_model_path"),
        "metadata_source": best_model_info.get("metadata_path"),
    }

    # Preserve model-specific metadata.
    excluded_keys = {
        "feature_columns",
        "categorical_columns",
        "category_vocabularies",
        "feature_defaults",
    }

    for key, value in model_metadata.items():

        if key not in canonical and key not in excluded_keys:
            canonical[key] = value

    return canonical


# =========================================================
# EXPORT PIPELINE
# =========================================================


def export_metadata(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Export canonical metadata for the selected model."""

    models_dir = Path(models_dir).resolve()

    logger.info("Starting metadata export.")

    logger.info(
        "Models directory: %s",
        models_dir,
    )

    # -----------------------------------------------------
    # Load model selection information
    # -----------------------------------------------------

    best_model_info, selection_file = resolve_best_model_info(models_dir)

    # -----------------------------------------------------
    # Identify selected model
    # -----------------------------------------------------

    model_name = get_selected_model(best_model_info)

    logger.info(
        "Selected model: %s",
        model_name,
    )

    # -----------------------------------------------------
    # Resolve metadata file
    # -----------------------------------------------------

    metadata_path = resolve_model_metadata_path(
        models_dir=models_dir,
        model_name=model_name,
        best_model_info=best_model_info,
    )

    logger.info(
        "Loading metadata: %s",
        metadata_path,
    )

    model_metadata = load_json(metadata_path)

    # -----------------------------------------------------
    # Build canonical metadata
    # -----------------------------------------------------

    canonical_metadata = build_canonical_metadata(
        model_metadata=model_metadata,
        best_model_info=best_model_info,
        model_name=model_name,
    )

    canonical_metadata["selection_file"] = str(selection_file)

    canonical_metadata["metadata_source"] = str(metadata_path)

    # -----------------------------------------------------
    # Validate final metadata
    # -----------------------------------------------------

    validate_metadata(canonical_metadata)

    # -----------------------------------------------------
    # Save output
    # -----------------------------------------------------

    output_path = models_dir / OUTPUT_METADATA

    save_json(
        canonical_metadata,
        output_path,
    )

    logger.info("Canonical metadata exported successfully.")

    logger.info(
        "Output: %s",
        output_path,
    )

    logger.info(
        "Features: %d",
        canonical_metadata["n_features"],
    )

    logger.info(
        "Categorical features: %d",
        len(canonical_metadata["categorical_columns"]),
    )

    return output_path


# =========================================================
# COMMAND LINE ARGUMENTS
# =========================================================


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Export canonical model feature metadata."
    )

    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing model metadata files.",
    )

    return parser.parse_args()


# =========================================================
# MAIN
# =========================================================


def main() -> None:
    """Execute metadata export."""

    setup_logging()

    args = parse_args()

    try:

        output_path = export_metadata(models_dir=args.models_dir)

        logger.info(
            "Metadata export completed: %s",
            output_path,
        )

    except (
        FileNotFoundError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:

        logger.exception(
            "Metadata export failed: %s",
            exc,
        )

        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
