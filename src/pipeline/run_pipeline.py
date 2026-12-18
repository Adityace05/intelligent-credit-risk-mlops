"""
End-to-End MLOps Pipeline Runner
================================

Unified CLI entrypoint to run discrete or full pipeline stages driven by
``configs/config.yaml``:

    python -m src.pipeline.run_pipeline --stage validate
    python -m src.pipeline.run_pipeline --stage features
    python -m src.pipeline.run_pipeline --stage train
    python -m src.pipeline.run_pipeline --stage export-metadata
    python -m src.pipeline.run_pipeline --stage all
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any, Callable

from src.data.load import DEFAULT_CONFIG_PATH, load_config

logger = logging.getLogger(__name__)

VALID_STAGES = (
    "validate",
    "features",
    "baseline",
    "train",
    "tune",
    "export-metadata",
    "all",
)


def _run_validate(_: dict[str, Any]) -> None:
    from src.data.validate import main as validate_main

    validate_main()


def _run_features(config: dict[str, Any]) -> None:
    from src.features.build_features import FeaturePipeline

    pipeline = FeaturePipeline(config=config)
    pipeline.build_all()


def _run_baseline(_: dict[str, Any]) -> None:
    from src.models.baseline import main as baseline_main

    baseline_main()


def _run_train(_: dict[str, Any]) -> None:
    from src.models.train import main as train_main

    train_main()


def _run_tune(_: dict[str, Any]) -> None:
    from src.models.tune import main as tune_main

    tune_main()


def _run_export_metadata(config: dict[str, Any]) -> None:
    from src.models.export_metadata import DEFAULT_MODELS_DIR, export_metadata

    models_dir = Path(config.get("paths", {}).get("models", DEFAULT_MODELS_DIR))
    export_metadata(models_dir=models_dir)


STAGE_HANDLERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "validate": _run_validate,
    "features": _run_features,
    "baseline": _run_baseline,
    "train": _run_train,
    "tune": _run_tune,
    "export-metadata": _run_export_metadata,
}


def run_pipeline(
    stage: str = "all",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> list[dict[str, Any]]:
    """Execute one or more pipeline stages and return execution summaries."""

    if stage not in VALID_STAGES:
        raise ValueError(
            f"Unsupported stage '{stage}'. Choose from: {list(VALID_STAGES)}"
        )

    config = load_config(config_path)

    stages_to_run = (
        ["validate", "features", "train", "export-metadata"]
        if stage == "all"
        else [stage]
    )

    results: list[dict[str, Any]] = []

    for current_stage in stages_to_run:
        logger.info("Starting pipeline stage: %s", current_stage)
        start = time.perf_counter()
        STAGE_HANDLERS[current_stage](config)
        elapsed = time.perf_counter() - start
        logger.info(
            "Completed pipeline stage '%s' in %.2f seconds.",
            current_stage,
            elapsed,
        )
        results.append(
            {
                "stage": current_stage,
                "status": "completed",
                "duration_seconds": round(elapsed, 3),
            }
        )

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Credit Risk MLOps pipeline stages.")
    parser.add_argument(
        "--stage",
        choices=VALID_STAGES,
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to YAML configuration file.",
    )
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    run_pipeline(stage=args.stage, config_path=args.config)


if __name__ == "__main__":
    main()
