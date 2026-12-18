"""
Export canonical feature metadata for model serving.

Supports:
    1. New training artifacts with model-selection metadata.
    2. Legacy artifacts with feature_metadata.json.
    3. XGBoost, LightGBM and CatBoost.

The exporter never invents categorical vocabularies.
"""

from __future__ import annotations

import argparse
import json
import logging
import math

from pathlib import Path
from typing import Any

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

OUTPUT_METADATA = "feature_metadata.json"

MISSING_CATEGORY = "__MISSING__"

BEST_MODEL_INFO_FILES = (
    "best_model_info.json",
    "best_tuned_model_info.json",
    "baseline_model_info.json",
)

MODEL_ARTIFACTS = {
    "xgboost": ("xgboost_model.pkl",),
    "lightgbm": (
        "lightgbm_model.pkl",
        "lightgbm_tuned_model.pkl",
        "lightgbm_baseline_model.pkl",
    ),
    "catboost": ("catboost_model.pkl",),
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
    "lightgbm_baseline": "lightgbm",
    "cat": "catboost",
    "catboostclassifier": "catboost",
}


# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


# ============================================================
# JSON UTILITIES
# ============================================================


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)

    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON file: {path}") from exc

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


# ============================================================
# MODEL NAME NORMALIZATION
# ============================================================


def normalize_model_name(
    model_name: str,
) -> str:
    """Normalize model names."""

    if not isinstance(model_name, str):
        raise TypeError("Model name must be a string.")

    normalized = model_name.strip().lower().replace(" ", "_").replace("-", "_")

    normalized = MODEL_ALIASES.get(
        normalized,
        normalized,
    )

    if normalized not in MODEL_ARTIFACTS:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Supported models: {list(MODEL_ARTIFACTS)}"
        )

    return normalized


# ============================================================
# MODEL SELECTION
# ============================================================


def resolve_best_model_info(
    models_dir: Path,
) -> tuple[dict[str, Any] | None, Path | None]:
    """
    Find model-selection metadata.

    Returns (None, None) for legacy artifacts.
    """

    for filename in BEST_MODEL_INFO_FILES:

        path = models_dir / filename

        if path.is_file():

            logger.info(
                "Using model selection file: %s",
                path,
            )

            return load_json(path), path

    logger.warning("No model-selection file found. " "Checking legacy artifacts.")

    return None, None


def get_selected_model(
    best_model_info: dict[str, Any],
) -> str:
    """Extract selected model name."""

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

            nested = value.get("model_name") or value.get("name") or value.get("model")

            if isinstance(nested, str):
                return normalize_model_name(nested)

    raise ValueError("Unable to identify selected model.")


def infer_model_from_artifacts(
    models_dir: Path,
) -> tuple[str, Path]:
    """
    Infer the model only when exactly one supported
    model artifact is available.
    """

    found = []

    for model_name, filenames in MODEL_ARTIFACTS.items():

        for filename in filenames:

            candidate = models_dir / filename

            if candidate.is_file():
                found.append((model_name, candidate))

    if not found:
        raise FileNotFoundError("No supported model artifact found.")

    if len(found) > 1:
        raise ValueError(
            "Multiple model artifacts found without "
            "selection metadata. Cannot safely infer "
            "the selected model: "
            f"{[str(path) for _, path in found]}"
        )

    return found[0]


# ============================================================
# PATH RESOLUTION
# ============================================================


def resolve_recorded_path(
    value: str,
    models_dir: Path,
) -> Path:
    """Resolve an artifact path."""

    path = Path(value).expanduser()

    if path.is_absolute():
        return path.resolve()

    candidates = (
        (PROJECT_ROOT / path).resolve(),
        (models_dir / path).resolve(),
    )

    for candidate in candidates:

        if candidate.is_file():
            return candidate

    return candidates[0]


def resolve_model_path(
    models_dir: Path,
    model_name: str,
    best_model_info: dict[str, Any] | None,
) -> Path:
    """Resolve the selected model artifact."""

    if best_model_info:

        for key in (
            "best_model_path",
            "model_path",
        ):

            value = best_model_info.get(key)

            if isinstance(value, str) and value.strip():

                candidate = resolve_recorded_path(
                    value,
                    models_dir,
                )

                if candidate.is_file():
                    return candidate

                raise FileNotFoundError(
                    f"Recorded model artifact does not exist: " f"{candidate}"
                )

    candidates = [
        models_dir / filename
        for filename in MODEL_ARTIFACTS[model_name]
        if (models_dir / filename).is_file()
    ]

    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one artifact for {model_name}; " f"found: {candidates}"
        )

    return candidates[0].resolve()


def resolve_metadata_path(
    models_dir: Path,
    best_model_info: dict[str, Any] | None,
) -> Path:
    """Resolve model-specific or legacy metadata."""

    if best_model_info:

        for key in (
            "metadata_path",
            "model_metadata_path",
        ):

            value = best_model_info.get(key)

            if isinstance(value, str) and value.strip():

                candidate = resolve_recorded_path(
                    value,
                    models_dir,
                )

                if candidate.is_file():
                    return candidate

                raise FileNotFoundError(
                    f"Recorded metadata does not exist: " f"{candidate}"
                )

    legacy_path = models_dir / OUTPUT_METADATA

    if legacy_path.is_file():
        return legacy_path

    raise FileNotFoundError("No model metadata file found.")


# ============================================================
# METADATA VALIDATION
# ============================================================


def validate_metadata(
    metadata: dict[str, Any],
) -> None:
    """Validate the serving metadata contract."""

    if not isinstance(metadata, dict):
        raise TypeError("Metadata must be a dictionary.")

    required = (
        "feature_columns",
        "feature_defaults",
    )

    missing = [key for key in required if key not in metadata]

    if missing:
        raise ValueError(f"Missing metadata fields: {missing}")

    columns = metadata["feature_columns"]

    defaults = metadata["feature_defaults"]

    categorical = metadata.get(
        "categorical_columns",
        [],
    )

    vocabularies = metadata.get(
        "category_vocabularies",
        {},
    )

    if not isinstance(columns, list) or not columns:
        raise ValueError("feature_columns must be a non-empty list.")

    if not all(isinstance(column, str) and column.strip() for column in columns):
        raise ValueError("Feature names must be non-empty strings.")

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate feature columns detected.")

    if not isinstance(defaults, dict):
        raise ValueError("feature_defaults must be a dictionary.")

    if not isinstance(categorical, list):
        raise ValueError("categorical_columns must be a list.")

    if len(categorical) != len(set(categorical)):
        raise ValueError("Duplicate categorical columns detected.")

    if not isinstance(vocabularies, dict):
        raise ValueError("category_vocabularies must be a dictionary.")

    feature_set = set(columns)
    categorical_set = set(categorical)

    if not categorical_set.issubset(feature_set):
        raise ValueError("Categorical columns must exist in feature_columns.")

    missing_defaults = feature_set - set(defaults)

    if missing_defaults:
        raise ValueError(
            "Missing feature defaults: " f"{sorted(missing_defaults)[:20]}"
        )

    missing_vocabularies = categorical_set - set(vocabularies)

    if missing_vocabularies:
        raise ValueError(
            "Missing categorical vocabularies: " f"{sorted(missing_vocabularies)}"
        )

    missing_token = metadata.get(
        "missing_category_token",
        MISSING_CATEGORY,
    )

    if not isinstance(missing_token, str) or not missing_token:
        raise ValueError("Invalid missing_category_token.")

    for column in columns:

        value = defaults[column]

        if column in categorical_set:

            vocabulary = vocabularies[column]

            if not isinstance(vocabulary, list) or not vocabulary:
                raise ValueError(f"Invalid vocabulary for {column}.")

            if not all(isinstance(category, str) for category in vocabulary):
                raise ValueError(f"Categories for {column} must be strings.")

            if len(vocabulary) != len(set(vocabulary)):
                raise ValueError(f"Duplicate categories for {column}.")

            if value not in vocabulary:
                raise ValueError(f"Default for {column} is not in its vocabulary.")

            if missing_token not in vocabulary:
                raise ValueError(f"Missing category token absent from {column}.")

        else:

            if isinstance(value, bool) or not isinstance(
                value,
                (int, float),
            ):
                raise ValueError(f"Numeric default for {column} must be numeric.")

            if not math.isfinite(float(value)):
                raise ValueError(f"Non-finite default found for {column}.")

    declared_count = metadata.get("n_features")

    if declared_count is not None:

        if isinstance(declared_count, bool) or declared_count != len(columns):
            raise ValueError("n_features does not match feature_columns.")

    logger.info(
        "Metadata validation successful | " "Features=%d | Categorical=%d",
        len(columns),
        len(categorical),
    )


# ============================================================
# CANONICAL METADATA
# ============================================================


def build_canonical_metadata(
    model_metadata: dict[str, Any],
    model_name: str,
    model_path: Path,
    best_model_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build metadata consumed by the serving API.

    Legacy metadata is upgraded only when its defaults
    are numeric. Categorical vocabularies are never guessed.
    """

    best_model_info = best_model_info or {}

    canonical = dict(model_metadata)

    # Legacy metadata did not store categorical details.
    if "categorical_columns" not in canonical:
        canonical["categorical_columns"] = []

    if "category_vocabularies" not in canonical:
        canonical["category_vocabularies"] = {}

    canonical.update(
        {
            "metadata_version": "2.2",
            "model_name": model_name,
            "selected_model": model_name,
            "model_path": str(
                model_path.relative_to(PROJECT_ROOT)
                if model_path.is_relative_to(PROJECT_ROOT)
                else model_path
            ),
            "n_features": len(canonical["feature_columns"]),
            "missing_category_token": canonical.get(
                "missing_category_token",
                MISSING_CATEGORY,
            ),
        }
    )

    # Preserve useful training metrics.
    metric_mapping = {
        "model_roc_auc": "model_roc_auc",
        "model_ks": "model_ks",
        "roc_auc": "selection_score",
        "ks": "selection_ks",
        "oof_roc_auc": "oof_roc_auc",
        "oof_ks": "oof_ks",
    }

    for source, destination in metric_mapping.items():

        value = best_model_info.get(source)

        if value is not None:
            canonical[destination] = value

    if best_model_info.get("selection_metric"):
        canonical["selection_metric"] = best_model_info["selection_metric"]

    return canonical


# ============================================================
# EXPORT PIPELINE
# ============================================================


def export_metadata(
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Export canonical serving metadata."""

    models_dir = Path(models_dir).resolve()

    logger.info(
        "Starting metadata export from %s",
        models_dir,
    )

    best_model_info, selection_path = resolve_best_model_info(models_dir)

    if best_model_info:

        model_name = get_selected_model(best_model_info)

    else:

        model_name, inferred_path = infer_model_from_artifacts(models_dir)

        logger.warning(
            "Selected model inferred from artifact: %s",
            inferred_path.name,
        )

    model_path = resolve_model_path(
        models_dir,
        model_name,
        best_model_info,
    )

    metadata_path = resolve_metadata_path(
        models_dir,
        best_model_info,
    )

    logger.info(
        "Reading feature metadata: %s",
        metadata_path,
    )

    model_metadata = load_json(metadata_path)

    canonical = build_canonical_metadata(
        model_metadata=model_metadata,
        model_name=model_name,
        model_path=model_path,
        best_model_info=best_model_info,
    )

    if selection_path:
        canonical["selection_file"] = str(selection_path.resolve())

    canonical["metadata_source"] = str(metadata_path.resolve())

    validate_metadata(canonical)

    output_path = models_dir / OUTPUT_METADATA

    save_json(
        canonical,
        output_path,
    )

    logger.info("Canonical metadata exported successfully.")

    logger.info(
        "Model: %s | Features: %d | Output: %s",
        model_name,
        canonical["n_features"],
        output_path,
    )

    return output_path


# ============================================================
# COMMAND LINE
# ============================================================


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(description="Export canonical model metadata.")

    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory containing model artifacts.",
    )

    return parser.parse_args()


def main() -> None:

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
