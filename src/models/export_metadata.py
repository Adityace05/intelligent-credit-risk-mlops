"""
Export canonical feature metadata for model serving.

The training pipeline generates model-specific metadata files such as:
    models/xgboost_metadata.json
    models/lightgbm_metadata.json
    models/catboost_metadata.json

This script reads the selected model from best_model_info.json,
validates its metadata, and exports:

    models/feature_metadata.json

The serving API should use this file to reconstruct the exact
feature order and categorical feature types expected by the model.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

BEST_MODEL_INFO = "best_model_info.json"
OUTPUT_METADATA = "feature_metadata.json"

MODEL_METADATA_CANDIDATES = {
    "xgboost": "xgboost_metadata.json",
    "lightgbm": "lightgbm_metadata.json",
    "catboost": "catboost_metadata.json",
}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def load_json(path: Path) -> dict[str, Any]:
    """Load and validate a JSON object."""

    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")

    return data


def normalize_model_name(model_name: str) -> str:
    """Normalize model names for metadata file lookup."""

    normalized = model_name.strip().lower()

    aliases = {
        "xgb": "xgboost",
        "xgboostclassifier": "xgboost",
        "lgbm": "lightgbm",
        "lightgbmclassifier": "lightgbm",
        "cat": "catboost",
        "catboostclassifier": "catboost",
    }

    return aliases.get(normalized, normalized)


def get_selected_model(best_model_info: dict[str, Any]) -> str:
    """Extract the selected model name from best_model_info.json."""

    possible_keys = (
        "best_model",
        "model_name",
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
        "Could not determine the selected model from "
        "best_model_info.json. Expected one of: "
        f"{', '.join(possible_keys)}"
    )


def resolve_model_metadata_path(
    models_dir: Path,
    model_name: str,
    best_model_info: dict[str, Any],
) -> Path:
    """Find the metadata file corresponding to the selected model."""

    # Prefer an explicitly recorded metadata path, if available.
    possible_path_keys = (
        "metadata_path",
        "model_metadata_path",
    )

    for key in possible_path_keys:
        value = best_model_info.get(key)

        if isinstance(value, str) and value.strip():
            candidate = Path(value)

            if not candidate.is_absolute():
                candidate = PROJECT_ROOT / candidate

            if candidate.exists():
                return candidate

    filename = MODEL_METADATA_CANDIDATES.get(
        model_name,
        f"{model_name}_metadata.json",
    )

    candidate = models_dir / filename

    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        f"Metadata for selected model '{model_name}' was not found. "
        f"Expected: {candidate}"
    )


def validate_metadata(metadata: dict[str, Any]) -> None:
    """Validate the metadata contract required by the serving API."""

    required_keys = (
        "feature_columns",
        "categorical_columns",
        "category_vocabularies",
        "feature_defaults",
    )

    missing_keys = [key for key in required_keys if key not in metadata]

    if missing_keys:
        raise ValueError(
            "Model metadata is incomplete. Missing keys: " f"{missing_keys}"
        )

    feature_columns = metadata["feature_columns"]
    categorical_columns = metadata["categorical_columns"]
    category_vocabularies = metadata["category_vocabularies"]
    feature_defaults = metadata["feature_defaults"]

    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("feature_columns must be a non-empty list.")

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Duplicate feature names found in feature_columns.")

    if not isinstance(categorical_columns, list):
        raise ValueError("categorical_columns must be a list.")

    if not isinstance(category_vocabularies, dict):
        raise ValueError("category_vocabularies must be a dictionary.")

    if not isinstance(feature_defaults, dict):
        raise ValueError("feature_defaults must be a dictionary.")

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
            "Missing default values for features: " f"{sorted(missing_defaults)[:20]}"
        )

    missing_vocabularies = categorical_set - set(category_vocabularies)

    if missing_vocabularies:
        raise ValueError(
            "Missing category vocabularies for categorical features: "
            f"{sorted(missing_vocabularies)}"
        )

    for column in categorical_columns:
        vocabulary = category_vocabularies[column]

        if not isinstance(vocabulary, list) or not vocabulary:
            raise ValueError(f"Invalid category vocabulary for '{column}'.")

        if len(vocabulary) != len(set(vocabulary)):
            raise ValueError(f"Duplicate categories found for '{column}'.")

        default_value = feature_defaults[column]

        if default_value not in vocabulary:
            raise ValueError(
                f"Default category '{default_value}' for '{column}' "
                "is not present in its category vocabulary."
            )

    logger.info(
        "Metadata validation successful: %d features, %d categorical.",
        len(feature_columns),
        len(categorical_columns),
    )


def build_canonical_metadata(
    model_metadata: dict[str, Any],
    best_model_info: dict[str, Any],
    model_name: str,
) -> dict[str, Any]:
    """Build the canonical metadata object consumed by the API."""

    validate_metadata(model_metadata)

    canonical = {
        "metadata_version": "2.0",
        "model_name": model_metadata.get(
            "model_name",
            model_name,
        ),
        "feature_columns": model_metadata["feature_columns"],
        "categorical_columns": model_metadata["categorical_columns"],
        "category_vocabularies": model_metadata["category_vocabularies"],
        "feature_defaults": model_metadata["feature_defaults"],
        "n_features": len(model_metadata["feature_columns"]),
        "n_training_samples": model_metadata.get("n_training_samples"),
        "random_seed": model_metadata.get("random_seed", 42),
        "missing_category_token": model_metadata.get(
            "missing_category_token",
            "__MISSING__",
        ),
        "best_fold": model_metadata.get("best_fold"),
        "best_fold_roc_auc": model_metadata.get("best_fold_roc_auc"),
        "oof_roc_auc": model_metadata.get("oof_roc_auc"),
        "oof_ks": model_metadata.get("oof_ks"),
        "selected_model": model_name,
    }

    # Preserve additional useful metadata from the training pipeline.
    excluded_keys = {
        "feature_columns",
        "categorical_columns",
        "category_vocabularies",
        "feature_defaults",
    }

    for key, value in model_metadata.items():
        if key not in canonical and key not in excluded_keys:
            canonical[key] = value

    # Include selected-model information when available.
    canonical["selection_metric"] = best_model_info.get(
        "selection_metric",
        "oof_roc_auc",
    )

    canonical["selection_score"] = best_model_info.get(
        "best_score",
        best_model_info.get("best_roc_auc"),
    )

    return canonical


def export_metadata(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Export canonical metadata for the selected model."""

    logger.info("Starting metadata export.")
    logger.info("Models directory: %s", models_dir)

    best_model_path = models_dir / BEST_MODEL_INFO
    best_model_info = load_json(best_model_path)

    model_name = get_selected_model(best_model_info)

    logger.info("Selected model: %s", model_name)

    metadata_path = resolve_model_metadata_path(
        models_dir=models_dir,
        model_name=model_name,
        best_model_info=best_model_info,
    )

    logger.info("Loading model metadata: %s", metadata_path)

    model_metadata = load_json(metadata_path)

    canonical_metadata = build_canonical_metadata(
        model_metadata=model_metadata,
        best_model_info=best_model_info,
        model_name=model_name,
    )

    output_path = models_dir / OUTPUT_METADATA
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            canonical_metadata,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    temporary_path.replace(output_path)

    logger.info("Canonical metadata exported successfully.")
    logger.info("Output: %s", output_path)
    logger.info("Features: %d", canonical_metadata["n_features"])
    logger.info(
        "Categorical features: %d",
        len(canonical_metadata["categorical_columns"]),
    )

    return output_path


def parse_args() -> argparse.Namespace:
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


def main() -> None:
    setup_logging()
    args = parse_args()

    try:
        export_metadata(models_dir=args.models_dir)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        logger.exception("Metadata export failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
