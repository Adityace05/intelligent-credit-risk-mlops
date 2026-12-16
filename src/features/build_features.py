"""
Master Feature Engineering Pipeline for Credit Risk Prediction.

Pipeline:
    1. Load application train/test data.
    2. Generate application-level features.
    3. Generate shared auxiliary features.
    4. Merge all engineered features.
    5. Validate feature integrity.
    6. Optimize memory usage.
    7. Save engineered features to Parquet.
    8. Generate feature schema metadata.

Auxiliary tables:
    - Bureau
    - Bureau Balance
    - Previous Applications
    - POS_CASH Balance
    - Installments Payments
    - Credit Card Balance
"""

from __future__ import annotations

import json
import logging
import time

from pathlib import Path
from typing import Optional, Any

import numpy as np
import pandas as pd

from rich.console import Console
from rich.table import Table

from src.data.load import (
    load_config,
    reduce_memory,
    load_train,
    load_test,
    load_supplementary,
)

from src.features.application_features import (
    create_application_features,
)

from src.features.bureau_features import (
    create_bureau_features,
)

from src.features.previous_loan_features import (
    create_previous_loan_features,
)

from src.features.other_tables_features import (
    create_other_tables_features,
)

# ---------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

console = Console()


# ---------------------------------------------------------
# Constants
# ---------------------------------------------------------

ID_COLUMN = "SK_ID_CURR"

TARGET_COLUMN = "TARGET"

SUPPORTED_SPLITS = {
    "train",
    "test",
}


# ---------------------------------------------------------
# Feature Pipeline
# ---------------------------------------------------------


class FeaturePipeline:
    """
    End-to-end feature engineering pipeline.

    Builds application features and merges aggregated
    auxiliary features for train and test datasets.
    """

    def __init__(
        self,
        config: Optional[dict] = None,
    ) -> None:

        self.config = config or load_config()

        self.raw_dir = Path(self.config["paths"]["data"]["raw"])

        self.features_dir = Path(self.config["paths"]["data"]["features"])

        self.reports_dir = Path(
            self.config["paths"].get(
                "reports",
                "reports",
            )
        )

        self.features_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.reports_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Shared auxiliary feature caches
        self._bureau_feat: Optional[pd.DataFrame] = None

        self._prev_feat: Optional[pd.DataFrame] = None

        self._other_feat: Optional[pd.DataFrame] = None

        self._shared_features_built = False

        self._shared_build_time = 0.0

        logger.info("FeaturePipeline initialized.")

        logger.info(
            "Raw data directory: %s",
            self.raw_dir,
        )

        logger.info(
            "Features directory: %s",
            self.features_dir,
        )

    # -----------------------------------------------------
    # General Validation Helpers
    # -----------------------------------------------------

    @staticmethod
    def _validate_dataframe(
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """
        Validate a feature DataFrame.
        """

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")

        if df.empty:
            raise ValueError(f"{name} is empty.")

        if ID_COLUMN not in df.columns:
            raise ValueError(f"{name} does not contain {ID_COLUMN}.")

        if df[ID_COLUMN].isna().any():
            raise ValueError(f"{name} contains missing applicant IDs.")

        if df.columns.duplicated().any():

            duplicates = df.columns[df.columns.duplicated()].tolist()

            raise ValueError(f"{name} contains duplicate columns: {duplicates}")

    @staticmethod
    def _validate_unique_ids(
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """
        Ensure one row per applicant.
        """

        duplicate_count = int(df[ID_COLUMN].duplicated().sum())

        if duplicate_count > 0:
            raise ValueError(
                f"{name} contains {duplicate_count:,} " f"duplicate applicant IDs."
            )

    @staticmethod
    def _validate_numeric_features(
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """
        Detect infinite values in numeric features.

        Missing values are allowed because they are common
        in the Home Credit dataset.
        """

        numeric_df = df.select_dtypes(include=[np.number])

        if numeric_df.empty:
            return

        values = numeric_df.to_numpy(
            dtype=np.float64,
            na_value=np.nan,
        )

        infinite_count = int(np.isinf(values).sum())

        if infinite_count > 0:
            raise ValueError(
                f"{name} contains {infinite_count:,} " "infinite numeric values."
            )

    # -----------------------------------------------------
    # Auxiliary Feature Validation
    # -----------------------------------------------------

    def _validate_auxiliary_features(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> pd.DataFrame:
        """
        Validate aggregated auxiliary feature tables.

        Each auxiliary table must contain exactly one row
        per applicant.
        """

        self._validate_dataframe(
            df,
            name,
        )

        self._validate_unique_ids(
            df,
            name,
        )

        self._validate_numeric_features(
            df,
            name,
        )

        if df.columns.tolist().count(ID_COLUMN) != 1:
            raise ValueError(f"{name} must contain exactly one {ID_COLUMN} column.")

        return df

    # -----------------------------------------------------
    # Build Shared Auxiliary Features
    # -----------------------------------------------------

    def _build_shared_features(self) -> None:
        """
        Build auxiliary features once.

        Shared features are cached and reused for both
        train and test datasets.
        """

        if self._shared_features_built:
            logger.info("Using cached auxiliary features.")
            return

        console.print("\n[bold cyan]BUILDING SHARED AUXILIARY FEATURES[/bold cyan]")

        start_time = time.time()

        # -------------------------------------------------
        # Bureau Features
        # -------------------------------------------------

        console.print("\n[cyan]1. Building Bureau Features[/cyan]")

        bureau = load_supplementary(
            "bureau",
            self.config,
        )

        bureau_balance = load_supplementary(
            "bureau_balance",
            self.config,
        )

        self._bureau_feat = create_bureau_features(
            bureau,
            bureau_balance,
        )

        self._bureau_feat = self._validate_auxiliary_features(
            self._bureau_feat,
            "Bureau features",
        )

        console.print(f"   Bureau features: {self._bureau_feat.shape}")

        # -------------------------------------------------
        # Previous Application Features
        # -------------------------------------------------

        console.print("\n[cyan]2. Building Previous Application Features[/cyan]")

        previous_applications = load_supplementary(
            "previous_application",
            self.config,
        )

        self._prev_feat = create_previous_loan_features(previous_applications)

        self._prev_feat = self._validate_auxiliary_features(
            self._prev_feat,
            "Previous application features",
        )

        console.print(f"   Previous application features: {self._prev_feat.shape}")

        # -------------------------------------------------
        # POS, Installments and Credit Card Features
        # -------------------------------------------------

        console.print(
            "\n[cyan]3. Building POS, Installments and Credit Card Features[/cyan]"
        )

        pos_cash = load_supplementary(
            "pos_cash_balance",
            self.config,
        )

        installments = load_supplementary(
            "installments_payments",
            self.config,
        )

        credit_card = load_supplementary(
            "credit_card_balance",
            self.config,
        )

        self._other_feat = create_other_tables_features(
            pos_cash,
            installments,
            credit_card,
        )

        self._other_feat = self._validate_auxiliary_features(
            self._other_feat,
            "Other auxiliary features",
        )

        console.print(f"   Other auxiliary features: {self._other_feat.shape}")

        # -------------------------------------------------
        # Complete Shared Feature Validation
        # -------------------------------------------------

        self._shared_features_built = True

        self._shared_build_time = time.time() - start_time

        console.print(
            "\n[bold green]Shared auxiliary features successfully built.[/bold green]"
        )

        logger.info(
            "Shared feature generation completed in %.2f seconds.",
            self._shared_build_time,
        )

    # -----------------------------------------------------
    # Check Feature Name Overlap
    # -----------------------------------------------------

    def _check_feature_overlaps(
        self,
        main_df: pd.DataFrame,
    ) -> None:
        """
        Detect feature-name collisions before merging.

        Prevents unexpected _x and _y columns.
        """

        feature_tables = {
            "bureau": self._bureau_feat,
            "previous": self._prev_feat,
            "other": self._other_feat,
        }

        existing_columns = set(main_df.columns)

        for table_name, feature_df in feature_tables.items():

            if feature_df is None:
                raise RuntimeError(f"{table_name} features have not been built.")

            auxiliary_columns = set(feature_df.columns) - {ID_COLUMN}

            overlapping = existing_columns & auxiliary_columns

            if overlapping:
                raise ValueError(
                    f"Feature name collision in {table_name}: " f"{sorted(overlapping)}"
                )

            existing_columns.update(auxiliary_columns)

    # -----------------------------------------------------
    # Merge Features
    # -----------------------------------------------------

    def _merge_features(
        self,
        main_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge application and auxiliary feature tables.

        Uses many-to-one validation to prevent row
        multiplication.
        """

        original_rows = len(main_df)

        self._check_feature_overlaps(main_df)

        feature_tables = [
            (
                "Bureau",
                self._bureau_feat,
            ),
            (
                "Previous Applications",
                self._prev_feat,
            ),
            (
                "Other Tables",
                self._other_feat,
            ),
        ]

        for table_name, feature_df in feature_tables:

            if feature_df is None:
                raise RuntimeError(f"{table_name} features are unavailable.")

            console.print(f"\n[cyan]Merging {table_name}...[/cyan]")

            main_df = main_df.merge(
                feature_df,
                on=ID_COLUMN,
                how="left",
                sort=False,
                validate="many_to_one",
            )

            if len(main_df) != original_rows:
                raise RuntimeError(
                    f"Row count changed after merging {table_name}. "
                    f"Expected {original_rows}, got {len(main_df)}."
                )

            console.print(f"   Resulting shape: {main_df.shape}")

        return main_df

    # -----------------------------------------------------
    # Build Single Split
    # -----------------------------------------------------

    def build_split(
        self,
        split: str = "train",
    ) -> pd.DataFrame:
        """
        Build engineered features for train or test.

        Parameters
        ----------
        split:
            Either 'train' or 'test'.

        Returns
        -------
        pd.DataFrame
            Fully engineered dataset.
        """

        split = str(split).strip().lower()

        if split not in SUPPORTED_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Supported values: {sorted(SUPPORTED_SPLITS)}"
            )

        console.print("\n" + "=" * 70)

        console.print(f"[bold magenta]BUILDING {split.upper()} FEATURES[/bold magenta]")

        console.print("=" * 70)

        start_time = time.time()

        # -------------------------------------------------
        # Load Main Application Dataset
        # -------------------------------------------------

        console.print("\n[cyan]Loading application data...[/cyan]")

        if split == "train":

            df = load_train(self.config)

        else:

            df = load_test(self.config)

        self._validate_dataframe(
            df,
            f"{split} application data",
        )

        self._validate_unique_ids(
            df,
            f"{split} application data",
        )

        original_rows = len(df)

        console.print(f"   Original shape: {df.shape}")

        # -------------------------------------------------
        # Application Features
        # -------------------------------------------------

        console.print("\n[cyan]Generating application features...[/cyan]")

        df = create_application_features(
            df,
            drop_categorical=False,
        )

        self._validate_dataframe(
            df,
            f"{split} application features",
        )

        self._validate_unique_ids(
            df,
            f"{split} application features",
        )

        if len(df) != original_rows:
            raise RuntimeError(
                "Application feature engineering changed "
                "the number of applicant rows."
            )

        # -------------------------------------------------
        # Shared Auxiliary Features
        # -------------------------------------------------

        self._build_shared_features()

        # -------------------------------------------------
        # Merge
        # -------------------------------------------------

        console.print("\n[cyan]Merging auxiliary features...[/cyan]")

        df = self._merge_features(df)

        # -------------------------------------------------
        # Final Validation
        # -------------------------------------------------

        console.print("\n[cyan]Validating final feature matrix...[/cyan]")

        self._validate_dataframe(
            df,
            f"{split} final features",
        )

        self._validate_unique_ids(
            df,
            f"{split} final features",
        )

        if len(df) != original_rows:
            raise RuntimeError(
                "Final dataset row count differs from original application data."
            )

        self._validate_numeric_features(
            df,
            f"{split} final features",
        )

        # -------------------------------------------------
        # Memory Optimization
        # -------------------------------------------------

        console.print("\n[cyan]Optimizing memory usage...[/cyan]")

        memory_before = df.memory_usage(deep=True).sum() / (1024**2)

        df = reduce_memory(df)

        memory_after = df.memory_usage(deep=True).sum() / (1024**2)

        memory_reduction = (
            (memory_before - memory_after) / memory_before * 100
            if memory_before > 0
            else 0.0
        )

        # -------------------------------------------------
        # Summary
        # -------------------------------------------------

        elapsed = time.time() - start_time

        console.print("\n" + "-" * 70)

        console.print(
            f"[bold green]{split.upper()} FEATURE ENGINEERING COMPLETED[/bold green]"
        )

        console.print(f"Rows: {len(df):,}")

        console.print(f"Features: {df.shape[1]:,}")

        console.print(f"Memory before optimization: {memory_before:.2f} MB")

        console.print(f"Memory after optimization: {memory_after:.2f} MB")

        console.print(f"Memory reduction: {memory_reduction:.2f}%")

        console.print(f"Execution time: {elapsed:.2f} seconds")

        console.print("-" * 70)

        logger.info(
            "%s feature engineering completed in %.2f seconds.",
            split,
            elapsed,
        )

        return df

    # -----------------------------------------------------
    # Save Parquet Safely
    # -----------------------------------------------------

    @staticmethod
    def _save_parquet(
        df: pd.DataFrame,
        path: Path,
    ) -> None:
        """
        Save DataFrame to Parquet using a temporary file.

        Replaces the destination only after the temporary
        file has been written successfully.
        """

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path = path.with_name(f"{path.stem}.tmp{path.suffix}")

        try:

            df.to_parquet(
                temporary_path,
                index=False,
                compression="snappy",
            )

            temporary_path.replace(path)

        except Exception:

            if temporary_path.exists():
                temporary_path.unlink()

            raise

        logger.info(
            "Saved Parquet file: %s",
            path,
        )

    # -----------------------------------------------------
    # Feature Schema Report
    # -----------------------------------------------------

    def _save_feature_schema(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
    ) -> dict[str, Any]:
        """
        Generate feature schema metadata.

        The TARGET column is excluded from train/test
        feature comparison.
        """

        train_features = [
            column for column in df_train.columns if column != TARGET_COLUMN
        ]

        test_features = df_test.columns.tolist()

        train_feature_set = set(train_features)

        test_feature_set = set(test_features)

        train_only = sorted(train_feature_set - test_feature_set)

        test_only = sorted(test_feature_set - train_feature_set)

        if train_only or test_only:

            raise ValueError(
                "Train/test feature schema mismatch. "
                f"Train-only: {train_only[:20]}; "
                f"Test-only: {test_only[:20]}"
            )

        # Preserve train feature order.
        if train_features != test_features:

            logger.warning(
                "Train and test feature orders differ. "
                "The schema report will use training feature order."
            )

        feature_schema = {
            "project": self.config.get(
                "project",
                {},
            ).get(
                "name",
                "Credit Risk MLOps",
            ),
            "n_train_rows": int(len(df_train)),
            "n_test_rows": int(len(df_test)),
            "n_features": int(len(train_features)),
            "target_column": TARGET_COLUMN,
            "id_column": ID_COLUMN,
            "feature_columns": train_features,
            "feature_dtypes": {
                column: str(df_train[column].dtype) for column in train_features
            },
            "categorical_columns": (
                df_train[train_features]
                .select_dtypes(include=["object", "category", "string"])
                .columns.tolist()
            ),
            "numeric_columns": (
                df_train[train_features]
                .select_dtypes(include=[np.number])
                .columns.tolist()
            ),
            "missing_values": {
                column: int(df_train[column].isna().sum())
                for column in train_features
                if df_train[column].isna().any()
            },
            "train_test_schema_match": True,
        }

        schema_path = self.reports_dir / "feature_schema.json"

        with open(
            schema_path,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                feature_schema,
                file,
                indent=4,
            )

        logger.info(
            "Feature schema saved to %s",
            schema_path,
        )

        return feature_schema

    # -----------------------------------------------------
    # Build All
    # -----------------------------------------------------

    def build_all(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Build train and test features and save both datasets.

        Also generates a feature schema report.
        """

        console.print(
            "\n[bold yellow]STARTING COMPLETE FEATURE ENGINEERING PIPELINE[/bold yellow]"
        )

        pipeline_start = time.time()

        # -------------------------------------------------
        # Train
        # -------------------------------------------------

        df_train = self.build_split("train")

        train_path = self.features_dir / "train_features.parquet"

        self._save_parquet(
            df_train,
            train_path,
        )

        train_size_mb = train_path.stat().st_size / (1024**2)

        console.print(f"\n[bold green]TRAIN DATA SAVED[/bold green]")

        console.print(f"Path: {train_path}")

        console.print(f"Size: {train_size_mb:.2f} MB")

        # -------------------------------------------------
        # Test
        # -------------------------------------------------

        df_test = self.build_split("test")

        test_path = self.features_dir / "test_features.parquet"

        self._save_parquet(
            df_test,
            test_path,
        )

        test_size_mb = test_path.stat().st_size / (1024**2)

        console.print(f"\n[bold green]TEST DATA SAVED[/bold green]")

        console.print(f"Path: {test_path}")

        console.print(f"Size: {test_size_mb:.2f} MB")

        # -------------------------------------------------
        # Feature Schema
        # -------------------------------------------------

        schema = self._save_feature_schema(
            df_train,
            df_test,
        )

        # -------------------------------------------------
        # Final Summary
        # -------------------------------------------------

        total_seconds = time.time() - pipeline_start

        console.print("\n" + "=" * 70)

        console.print(
            "[bold magenta]FEATURE ENGINEERING PIPELINE COMPLETED[/bold magenta]"
        )

        console.print("=" * 70)

        summary_table = Table(title="Pipeline Summary")

        summary_table.add_column("Metric")

        summary_table.add_column(
            "Train",
            justify="right",
        )

        summary_table.add_column(
            "Test",
            justify="right",
        )

        summary_table.add_row(
            "Rows",
            f"{len(df_train):,}",
            f"{len(df_test):,}",
        )

        summary_table.add_row(
            "Columns",
            f"{df_train.shape[1]:,}",
            f"{df_test.shape[1]:,}",
        )

        summary_table.add_row(
            "File Size",
            f"{train_size_mb:.2f} MB",
            f"{test_size_mb:.2f} MB",
        )

        console.print(summary_table)

        console.print(f"\nTotal features: {schema['n_features']:,}")

        console.print(f"Shared feature build time: {self._shared_build_time:.2f}s")

        console.print(f"Total pipeline time: {total_seconds / 60:.2f} minutes")

        console.print(f"Feature schema: {self.reports_dir / 'feature_schema.json'}")

        console.print("\n[bold green]ALL FEATURES SUCCESSFULLY GENERATED[/bold green]")

        logger.info(
            "Complete feature engineering pipeline finished in %.2f seconds.",
            total_seconds,
        )

        return df_train, df_test


# ---------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------


def main() -> None:
    """Run the complete feature engineering pipeline."""

    pipeline = FeaturePipeline()

    pipeline.build_all()


if __name__ == "__main__":
    main()
