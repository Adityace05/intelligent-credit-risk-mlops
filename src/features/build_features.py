"""
Master Feature Engineering Pipeline for Credit Risk Prediction.

Pipeline:
    1. Load application train/test data.
    2. Generate application-level features.
    3. Generate auxiliary features.
    4. Merge auxiliary features.
    5. Validate feature integrity.
    6. Synchronize train/test schemas.
    7. Optimize memory usage.
    8. Save engineered datasets to Parquet.
    9. Generate feature schema metadata.
"""

from __future__ import annotations

import json
import logging
import time

from pathlib import Path
from typing import Any, Optional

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

# ============================================================
# LOGGING
# ============================================================

logger = logging.getLogger(__name__)

console = Console()


# ============================================================
# CONSTANTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_ID_COLUMN = "SK_ID_CURR"

DEFAULT_TARGET_COLUMN = "TARGET"

SUPPORTED_SPLITS = {"train", "test"}


# ============================================================
# FEATURE PIPELINE
# ============================================================


class FeaturePipeline:
    """
    End-to-end feature engineering pipeline.

    Generates application and auxiliary features,
    merges them, validates the resulting datasets,
    and saves train/test feature matrices.
    """

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
    ) -> None:

        self.config = config if config is not None else load_config()

        if not isinstance(self.config, dict):
            raise TypeError("Configuration must be a dictionary.")

        # ----------------------------------------------------
        # Configurable column names
        # ----------------------------------------------------

        data_config = self.config.get("data", {})

        self.id_column = data_config.get(
            "id_column",
            DEFAULT_ID_COLUMN,
        )

        self.target_column = data_config.get(
            "target_column",
            DEFAULT_TARGET_COLUMN,
        )

        # ----------------------------------------------------
        # Resolve project paths
        # ----------------------------------------------------

        try:

            data_paths = self.config["paths"]["data"]

            self.raw_dir = self._resolve_path(data_paths["raw"])

            self.features_dir = self._resolve_path(data_paths["features"])

            self.reports_dir = self._resolve_path(
                self.config["paths"].get(
                    "reports",
                    "reports",
                )
            )

        except (KeyError, TypeError) as exc:

            raise KeyError(
                "Configuration must contain paths.data.raw " "and paths.data.features."
            ) from exc

        self.features_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.reports_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ----------------------------------------------------
        # Auxiliary feature cache
        # ----------------------------------------------------

        self._bureau_feat: Optional[pd.DataFrame] = None

        self._prev_feat: Optional[pd.DataFrame] = None

        self._other_feat: Optional[pd.DataFrame] = None

        self._shared_features_built = False

        self._shared_build_time = 0.0

        logger.info("FeaturePipeline initialized.")

        logger.info(
            "Project root: %s",
            PROJECT_ROOT,
        )

        logger.info(
            "Raw directory: %s",
            self.raw_dir,
        )

        logger.info(
            "Features directory: %s",
            self.features_dir,
        )

        logger.info(
            "Reports directory: %s",
            self.reports_dir,
        )

    # ========================================================
    # PATH HELPERS
    # ========================================================

    @staticmethod
    def _resolve_path(
        path: str | Path,
    ) -> Path:
        """Resolve a path relative to the project root."""

        path = Path(path)

        if path.is_absolute():
            return path.resolve()

        return (PROJECT_ROOT / path).resolve()

    # ========================================================
    # DATAFRAME VALIDATION
    # ========================================================

    def _validate_dataframe(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """Validate DataFrame structure and applicant IDs."""

        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"{name} must be a pandas DataFrame.")

        if df.empty:
            raise ValueError(f"{name} is empty.")

        if df.columns.duplicated().any():

            duplicates = df.columns[df.columns.duplicated()].tolist()

            raise ValueError(f"{name} contains duplicate columns: {duplicates}")

        if self.id_column not in df.columns:
            raise ValueError(f"{name} does not contain {self.id_column}.")

        if df[self.id_column].isna().any():
            raise ValueError(f"{name} contains missing applicant IDs.")

    # ========================================================
    # ID NORMALIZATION
    # ========================================================

    def _normalize_ids(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> pd.DataFrame:
        """
        Normalize applicant IDs to int64 without using
        float64 as an intermediate representation.
        """

        df = df.copy()

        numeric_ids = pd.to_numeric(
            df[self.id_column],
            errors="coerce",
        )

        if numeric_ids.isna().any():
            raise ValueError(f"{name} contains non-numeric applicant IDs.")

        int64_info = np.iinfo(np.int64)

        normalized_ids = []

        for value in numeric_ids:

            # Convert each value to an integer only after
            # checking that it is finite and integral.
            if pd.isna(value):
                raise ValueError(f"{name} contains missing applicant IDs.")

            if isinstance(value, (float, np.floating)):

                if not np.isfinite(value):
                    raise ValueError(f"{name} contains infinite applicant IDs.")

                if not value.is_integer():
                    raise ValueError(f"{name} contains non-integer applicant IDs.")

            integer_value = int(value)

            if not (int64_info.min <= integer_value <= int64_info.max):
                raise ValueError(f"{name} contains applicant IDs outside int64 range.")

            normalized_ids.append(integer_value)

        df[self.id_column] = pd.Series(
            normalized_ids,
            index=df.index,
            dtype="int64",
        )

        return df

    # ========================================================
    # UNIQUE ID VALIDATION
    # ========================================================

    def _validate_unique_ids(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """Ensure one row per applicant."""

        duplicate_count = int(df[self.id_column].duplicated().sum())

        if duplicate_count:

            raise ValueError(
                f"{name} contains {duplicate_count:,} " "duplicate applicant IDs."
            )

    # ========================================================
    # NUMERIC FEATURE VALIDATION
    # ========================================================

    @staticmethod
    def _validate_numeric_features(
        df: pd.DataFrame,
        name: str,
    ) -> None:
        """
        Detect infinite values in numeric columns.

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

        if infinite_count:

            raise ValueError(
                f"{name} contains {infinite_count:,} " "infinite numeric values."
            )

    # ========================================================
    # TARGET VALIDATION
    # ========================================================

    def _validate_target(
        self,
        df: pd.DataFrame,
    ) -> None:
        """Validate binary target values in training data."""

        if self.target_column not in df.columns:

            raise ValueError(f"Training dataset is missing {self.target_column}.")

        target = df[self.target_column]

        if target.isna().any():

            raise ValueError("Training target contains missing values.")

        numeric_target = pd.to_numeric(
            target,
            errors="coerce",
        )

        if numeric_target.isna().any():

            raise ValueError("Training target contains non-numeric values.")

        invalid_values = set(numeric_target.unique()) - {0, 1}

        if invalid_values:

            raise ValueError(
                "Target must contain only binary values 0 and 1. "
                f"Found: {list(invalid_values)[:10]}"
            )

        if numeric_target.nunique() != 2:

            raise ValueError("Training target must contain both classes: 0 and 1.")

    # ========================================================
    # AUXILIARY FEATURE VALIDATION
    # ========================================================

    def _validate_auxiliary_features(
        self,
        df: pd.DataFrame,
        name: str,
    ) -> pd.DataFrame:
        """
        Validate aggregated auxiliary features.

        Each auxiliary DataFrame must contain exactly
        one row per applicant.
        """

        self._validate_dataframe(
            df,
            name,
        )

        df = self._normalize_ids(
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

        return df

    # ========================================================
    # BUILD SHARED AUXILIARY FEATURES
    # ========================================================

    def _build_shared_features(self) -> None:
        """
        Generate auxiliary features once.

        Results are cached and reused for train and test.
        """

        if self._shared_features_built:

            logger.info("Using cached auxiliary features.")

            return

        console.print("\n[bold cyan]BUILDING SHARED AUXILIARY FEATURES[/bold cyan]")

        start_time = time.time()

        try:

            # ------------------------------------------------
            # 1. Bureau features
            # ------------------------------------------------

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

            # ------------------------------------------------
            # 2. Previous application features
            # ------------------------------------------------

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

            console.print(
                f"   Previous application features: " f"{self._prev_feat.shape}"
            )

            # ------------------------------------------------
            # 3. POS, installments and credit card
            # ------------------------------------------------

            console.print(
                "\n[cyan]3. Building POS, Installments "
                "and Credit Card Features[/cyan]"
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

            console.print(f"   Other auxiliary features: " f"{self._other_feat.shape}")

            # ------------------------------------------------
            # Cache successfully generated features
            # ------------------------------------------------

            self._shared_build_time = time.time() - start_time

            self._shared_features_built = True

            console.print(
                "\n[bold green]Shared auxiliary features "
                "successfully built.[/bold green]"
            )

            logger.info(
                "Shared feature generation completed in %.2f seconds.",
                self._shared_build_time,
            )

        except Exception:

            self._bureau_feat = None

            self._prev_feat = None

            self._other_feat = None

            self._shared_features_built = False

            logger.exception("Failed to build auxiliary features.")

            raise

    # ========================================================
    # FEATURE COLLISION VALIDATION
    # ========================================================

    def _check_feature_overlaps(
        self,
        main_df: pd.DataFrame,
    ) -> None:
        """Detect duplicate feature names before merging."""

        feature_tables = {
            "bureau": self._bureau_feat,
            "previous_applications": self._prev_feat,
            "other_tables": self._other_feat,
        }

        existing_columns = set(main_df.columns)

        for table_name, feature_df in feature_tables.items():

            if feature_df is None:

                raise RuntimeError(f"{table_name} features have not been built.")

            auxiliary_columns = set(feature_df.columns) - {self.id_column}

            overlapping = existing_columns & auxiliary_columns

            if overlapping:

                raise ValueError(
                    f"Feature name collision in {table_name}: " f"{sorted(overlapping)}"
                )

            existing_columns.update(auxiliary_columns)

    # ========================================================
    # MERGE FEATURES
    # ========================================================

    def _merge_features(
        self,
        main_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge application and auxiliary feature tables.

        Uses many-to-one validation to prevent row multiplication.
        """

        original_rows = len(main_df)

        original_ids = main_df[self.id_column].to_numpy(copy=True)

        self._check_feature_overlaps(main_df)

        feature_tables = [
            ("Bureau", self._bureau_feat),
            ("Previous Applications", self._prev_feat),
            ("Other Tables", self._other_feat),
        ]

        for table_name, feature_df in feature_tables:

            if feature_df is None:

                raise RuntimeError(f"{table_name} features are unavailable.")

            logger.info(
                "Merging %s features.",
                table_name,
            )

            main_df = main_df.merge(
                feature_df,
                on=self.id_column,
                how="left",
                sort=False,
                validate="one_to_one",
            )

            if len(main_df) != original_rows:

                raise RuntimeError(
                    f"Row count changed after merging {table_name}. "
                    f"Expected {original_rows}, got {len(main_df)}."
                )

            if not np.array_equal(
                main_df[self.id_column].to_numpy(),
                original_ids,
            ):

                raise RuntimeError(
                    f"Applicant ordering changed after merging {table_name}."
                )

        return main_df

    # ========================================================
    # BUILD SINGLE DATA SPLIT
    # ========================================================

    def build_split(
        self,
        split: str = "train",
    ) -> pd.DataFrame:
        """
        Build engineered features for train or test.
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

        # ------------------------------------------------
        # Load application data
        # ------------------------------------------------

        console.print("\n[cyan]Loading application data...[/cyan]")

        if split == "train":

            df = load_train(self.config)

            self._validate_target(df)

        else:

            df = load_test(self.config)

            if self.target_column in df.columns:

                raise ValueError("Test dataset unexpectedly contains TARGET.")

        self._validate_dataframe(
            df,
            f"{split} application data",
        )

        df = self._normalize_ids(
            df,
            f"{split} application data",
        )

        self._validate_unique_ids(
            df,
            f"{split} application data",
        )

        original_rows = len(df)

        original_ids = df[self.id_column].to_numpy(copy=True)

        console.print(f"   Original shape: {df.shape}")

        # ------------------------------------------------
        # Application feature engineering
        # ------------------------------------------------

        console.print("\n[cyan]Generating application features...[/cyan]")

        df = create_application_features(
            df,
            drop_categorical=False,
        )

        self._validate_dataframe(
            df,
            f"{split} application features",
        )

        df = self._normalize_ids(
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

        if not np.array_equal(
            df[self.id_column].to_numpy(),
            original_ids,
        ):

            raise RuntimeError(
                "Application feature engineering changed applicant ordering."
            )

        # ------------------------------------------------
        # Build shared auxiliary features
        # ------------------------------------------------

        self._build_shared_features()

        # ------------------------------------------------
        # Merge auxiliary features
        # ------------------------------------------------

        console.print("\n[cyan]Merging auxiliary features...[/cyan]")

        df = self._merge_features(df)

        # ------------------------------------------------
        # Final validation
        # ------------------------------------------------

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
                "Final dataset row count differs from " "original application data."
            )

        if split == "train":

            self._validate_target(df)

        self._validate_numeric_features(
            df,
            f"{split} final features",
        )

        # ------------------------------------------------
        # Memory optimization
        # ------------------------------------------------

        console.print("\n[cyan]Optimizing memory usage...[/cyan]")

        memory_before = df.memory_usage(deep=True).sum() / (1024**2)

        df = reduce_memory(df)

        memory_after = df.memory_usage(deep=True).sum() / (1024**2)

        memory_reduction = (
            (memory_before - memory_after) / memory_before * 100
            if memory_before > 0
            else 0.0
        )

        elapsed = time.time() - start_time

        # ------------------------------------------------
        # Summary
        # ------------------------------------------------

        console.print("\n" + "-" * 70)

        console.print(
            f"[bold green]{split.upper()} FEATURE ENGINEERING COMPLETED[/bold green]"
        )

        console.print(f"Rows: {len(df):,}")

        console.print(f"Columns: {df.shape[1]:,}")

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

    # ========================================================
    # TRAIN / TEST SCHEMA ALIGNMENT
    # ========================================================

    @staticmethod
    def _align_train_test_schema(
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
        target_column: str = DEFAULT_TARGET_COLUMN,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Ensure train and test have identical feature columns
        in identical order.

        Synchronizes categorical levels across both datasets.
        """

        df_train = df_train.copy()

        df_test = df_test.copy()

        if target_column not in df_train.columns:

            raise ValueError(f"Training dataset is missing {target_column}.")

        if target_column in df_test.columns:

            raise ValueError(f"Test dataset unexpectedly contains {target_column}.")

        train_features = [
            column for column in df_train.columns if column != target_column
        ]

        test_features = df_test.columns.tolist()

        train_set = set(train_features)

        test_set = set(test_features)

        train_only = sorted(train_set - test_set)

        test_only = sorted(test_set - train_set)

        if train_only or test_only:

            raise ValueError(
                "Train/test feature schema mismatch. "
                f"Train-only: {train_only[:20]}; "
                f"Test-only: {test_only[:20]}"
            )

        # Preserve training feature order.
        df_test = df_test.reindex(columns=train_features)

        # ------------------------------------------------
        # Synchronize categorical levels
        # ------------------------------------------------

        categorical_columns = [
            column
            for column in train_features
            if (
                isinstance(
                    df_train[column].dtype,
                    pd.CategoricalDtype,
                )
                or isinstance(
                    df_test[column].dtype,
                    pd.CategoricalDtype,
                )
            )
        ]

        for column in categorical_columns:

            train_values = df_train[column].astype("object")

            test_values = df_test[column].astype("object")

            categories = pd.Index(
                pd.concat(
                    [
                        train_values,
                        test_values,
                    ],
                    ignore_index=True,
                )
                .dropna()
                .unique()
            )

            df_train[column] = pd.Categorical(
                train_values,
                categories=categories,
            )

            df_test[column] = pd.Categorical(
                test_values,
                categories=categories,
            )

        # ------------------------------------------------
        # Validate and reconcile data types
        # ------------------------------------------------

        for column in train_features:

            train_dtype = df_train[column].dtype

            test_dtype = df_test[column].dtype

            if train_dtype == test_dtype:
                continue

            if (
                pd.api.types.is_numeric_dtype(train_dtype)
                and pd.api.types.is_numeric_dtype(test_dtype)
                and not pd.api.types.is_bool_dtype(train_dtype)
                and not pd.api.types.is_bool_dtype(test_dtype)
            ):

                has_missing = df_train[column].isna().any() or df_test[column].isna().any()

                if has_missing and (
                    pd.api.types.is_integer_dtype(train_dtype)
                    or pd.api.types.is_integer_dtype(test_dtype)
                ):
                    common_dtype: Any = np.float64
                else:
                    train_np = getattr(train_dtype, "numpy_dtype", train_dtype)
                    test_np = getattr(test_dtype, "numpy_dtype", test_dtype)
                    common_dtype = np.result_type(train_np, test_np)

                df_train[column] = df_train[column].astype(common_dtype)
                df_test[column] = df_test[column].astype(common_dtype)
                continue

            raise TypeError(
                f"Train/test dtype mismatch for '{column}': "
                f"train={train_dtype}, test={test_dtype}"
            )

        logger.info(
            "Train/test schema successfully aligned. " "Features: %s",
            len(train_features),
        )

        return df_train, df_test

    # ========================================================
    # SAVE PARQUET
    # ========================================================

    @staticmethod
    def _save_parquet(
        df: pd.DataFrame,
        path: Path,
        id_column: str = DEFAULT_ID_COLUMN,
    ) -> None:
        """
        Save DataFrame to Parquet using a temporary file.

        The destination is replaced only after successful writing.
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

            # Verify the generated Parquet file.
            verification = pd.read_parquet(
                temporary_path,
                columns=[id_column],
            )

            if len(verification) != len(df):

                raise RuntimeError("Parquet verification failed: row count mismatch.")

            temporary_path.replace(path)

        except ImportError as exc:

            if temporary_path.exists():
                temporary_path.unlink()

            raise ImportError(
                "Parquet support is unavailable. " "Install pyarrow or fastparquet."
            ) from exc

        except Exception:

            if temporary_path.exists():
                temporary_path.unlink()

            raise

        logger.info(
            "Saved Parquet file: %s",
            path,
        )

    # ========================================================
    # FEATURE SCHEMA METADATA
    # ========================================================

    def _save_feature_schema(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
    ) -> dict[str, Any]:
        """Generate feature schema metadata."""

        train_features = [
            column for column in df_train.columns if column != self.target_column
        ]

        test_features = df_test.columns.tolist()

        if train_features != test_features:

            raise ValueError("Train/test feature columns or ordering do not match.")

        categorical_columns = (
            df_train[train_features]
            .select_dtypes(include=["object", "category", "string"])
            .columns.tolist()
        )

        numeric_columns = (
            df_train[train_features].select_dtypes(include=[np.number]).columns.tolist()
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
            "n_train_columns": int(df_train.shape[1]),
            "n_test_columns": int(df_test.shape[1]),
            "n_features": int(len(train_features)),
            "id_column": self.id_column,
            "target_column": self.target_column,
            "feature_columns": train_features,
            "feature_dtypes": {
                column: str(df_train[column].dtype) for column in train_features
            },
            "categorical_columns": categorical_columns,
            "numeric_columns": numeric_columns,
            "missing_values": {
                column: int(df_train[column].isna().sum())
                for column in train_features
                if df_train[column].isna().any()
            },
            "test_missing_values": {
                column: int(df_test[column].isna().sum())
                for column in train_features
                if df_test[column].isna().any()
            },
            "train_test_schema_match": True,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        schema_path = self.reports_dir / "feature_schema.json"

        temporary_path = schema_path.with_suffix(".tmp")

        try:

            with temporary_path.open(
                "w",
                encoding="utf-8",
            ) as file:

                json.dump(
                    feature_schema,
                    file,
                    indent=4,
                    allow_nan=False,
                )

            temporary_path.replace(schema_path)

        except Exception:

            if temporary_path.exists():
                temporary_path.unlink()

            raise

        logger.info(
            "Feature schema saved to %s",
            schema_path,
        )

        return feature_schema

    # ========================================================
    # BUILD ALL
    # ========================================================

    def build_all(
        self,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Build train and test features.

        Align schemas, validate and save both datasets.
        """

        console.print(
            "\n[bold yellow]STARTING COMPLETE FEATURE "
            "ENGINEERING PIPELINE[/bold yellow]"
        )

        pipeline_start = time.time()

        # ------------------------------------------------
        # Build training features
        # ------------------------------------------------

        df_train = self.build_split("train")

        # ------------------------------------------------
        # Build test features
        # ------------------------------------------------

        df_test = self.build_split("test")

        # ------------------------------------------------
        # Align train/test schemas
        # ------------------------------------------------

        console.print("\n[cyan]Aligning train/test feature schemas...[/cyan]")

        df_train, df_test = self._align_train_test_schema(
            df_train,
            df_test,
            target_column=self.target_column,
        )

        # ------------------------------------------------
        # Final validation
        # ------------------------------------------------

        self._validate_numeric_features(
            df_train,
            "Final training features",
        )

        self._validate_numeric_features(
            df_test,
            "Final test features",
        )

        self._validate_target(df_train)

        # ------------------------------------------------
        # Generate schema metadata
        # ------------------------------------------------

        schema = self._save_feature_schema(
            df_train,
            df_test,
        )

        # ------------------------------------------------
        # Save datasets
        # ------------------------------------------------

        train_path = self.features_dir / "train_features.parquet"

        test_path = self.features_dir / "test_features.parquet"

        console.print("\n[cyan]Saving engineered datasets...[/cyan]")

        self._save_parquet(
            df_train,
            train_path,
            self.id_column,
        )

        self._save_parquet(
            df_test,
            test_path,
            self.id_column,
        )

        train_size_mb = train_path.stat().st_size / (1024**2)

        test_size_mb = test_path.stat().st_size / (1024**2)

        # ------------------------------------------------
        # Summary
        # ------------------------------------------------

        total_seconds = time.time() - pipeline_start

        summary_table = Table(title="Feature Engineering Summary")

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

        console.print("\n" + "=" * 70)

        console.print("[bold magenta]FEATURE ENGINEERING COMPLETED[/bold magenta]")

        console.print("=" * 70)

        console.print(summary_table)

        console.print(f"\nTotal model features: {schema['n_features']:,}")

        console.print(
            f"Shared feature build time: " f"{self._shared_build_time:.2f} seconds"
        )

        console.print(f"Total execution time: " f"{total_seconds / 60:.2f} minutes")

        console.print(f"Feature schema: " f"{self.reports_dir / 'feature_schema.json'}")

        console.print("\n[bold green]ALL FEATURES SUCCESSFULLY GENERATED[/bold green]")

        logger.info(
            "Feature pipeline completed in %.2f seconds.",
            total_seconds,
        )

        return df_train, df_test


# ============================================================
# CLI ENTRY POINT
# ============================================================


def main() -> None:
    """Run the complete feature engineering pipeline."""

    pipeline = FeaturePipeline()

    pipeline.build_all()


if __name__ == "__main__":

    main()
