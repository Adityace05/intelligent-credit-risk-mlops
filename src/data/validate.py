"""
Data Validation Module
======================

Validates Home Credit Default Risk datasets.

Checks:
    - Dataset dimensions
    - Column names and duplicates
    - Target distribution
    - Missing values
    - Data types
    - Duplicate records
    - Applicant ID integrity
    - Infinite values
    - Constant columns

Provides a structured validation report.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from rich.console import Console
from rich.table import Table

from src.data.load import load_config, load_train

logger = logging.getLogger(__name__)

console = Console()


# ============================================================
# 1. DATA VALIDATOR
# ============================================================


class DataValidator:
    """
    Validate data quality and structural integrity.

    Parameters
    ----------
    df:
        Input DataFrame.

    target_col:
        Target column name.

    id_col:
        Applicant identifier column.

    missing_warning_threshold:
        Missing percentage that generates a warning.

    missing_error_threshold:
        Missing percentage that generates an error.
        None disables missing-value errors.

    target_classes:
        Allowed target classes.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str = "TARGET",
        id_col: str = "SK_ID_CURR",
        missing_warning_threshold: float = 0.30,
        missing_error_threshold: float | None = None,
        target_classes: list[int] | tuple[int, ...] = (0, 1),
    ) -> None:

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        if not isinstance(target_col, str) or not target_col.strip():
            raise ValueError("target_col must be a non-empty string.")

        if not isinstance(id_col, str) or not id_col.strip():
            raise ValueError("id_col must be a non-empty string.")

        self.df = df

        self.target_col = target_col
        self.id_col = id_col

        self.missing_warning_threshold = float(missing_warning_threshold)

        self.missing_error_threshold = (
            float(missing_error_threshold)
            if missing_error_threshold is not None
            else None
        )

        self.target_classes = list(target_classes)

        if not 0 <= self.missing_warning_threshold <= 1:
            raise ValueError("missing_warning_threshold must be between 0 and 1.")

        if (
            self.missing_error_threshold is not None
            and not 0 <= self.missing_error_threshold <= 1
        ):
            raise ValueError("missing_error_threshold must be between 0 and 1.")

        if (
            self.missing_error_threshold is not None
            and self.missing_error_threshold < self.missing_warning_threshold
        ):
            raise ValueError(
                "missing_error_threshold must be greater than "
                "or equal to missing_warning_threshold."
            )

        if not self.target_classes:
            raise ValueError("target_classes cannot be empty.")

        if len(self.target_classes) != len(set(self.target_classes)):
            raise ValueError("target_classes cannot contain duplicates.")

        self.errors: list[str] = []
        self.warnings: list[str] = []

    # ========================================================
    # 2. GENERAL HELPERS
    # ========================================================

    def _add_error(self, message: str) -> None:
        """Register a validation error."""

        if message not in self.errors:
            self.errors.append(message)

        logger.error(message)

    def _add_warning(self, message: str) -> None:
        """Register a validation warning."""

        if message not in self.warnings:
            self.warnings.append(message)

        logger.warning(message)

    @staticmethod
    def _to_python(value: Any) -> Any:
        """Convert NumPy scalar values into Python values."""

        if isinstance(value, np.generic):
            return value.item()

        return value

    # ========================================================
    # 3. SHAPE VALIDATION
    # ========================================================

    def check_shape(self) -> dict[str, Any]:
        """Validate dataset dimensions."""

        rows, columns = self.df.shape

        memory_bytes = int(self.df.memory_usage(deep=True).sum())

        result = {
            "rows": int(rows),
            "columns": int(columns),
            "memory_bytes": memory_bytes,
            "memory_mb": float(memory_bytes / (1024**2)),
            "is_empty": bool(self.df.empty),
        }

        if self.df.empty:
            self._add_error("Dataset is empty.")

        if columns == 0:
            self._add_error("Dataset contains no columns.")

        return result

    # ========================================================
    # 4. COLUMN VALIDATION
    # ========================================================

    def check_columns(self) -> dict[str, Any]:
        """Check column names and duplicate columns."""

        duplicate_columns = self.df.columns[self.df.columns.duplicated()].tolist()

        empty_column_names = [
            str(column) for column in self.df.columns if not str(column).strip()
        ]

        if duplicate_columns:
            self._add_error(f"Duplicate column names found: {duplicate_columns}")

        if empty_column_names:
            self._add_error("Dataset contains empty column names.")

        return {
            "total_columns": int(len(self.df.columns)),
            "duplicate_columns": duplicate_columns,
            "empty_column_names": empty_column_names,
            "column_names": [str(column) for column in self.df.columns],
        }

    # ========================================================
    # 5. TARGET VALIDATION
    # ========================================================

    def check_target(self) -> dict[str, Any]:
        """Validate target values and class distribution."""

        if self.target_col not in self.df.columns:

            self._add_error(f"Target column '{self.target_col}' is missing.")

            return {}

        if self.df.empty:
            return {}

        if list(self.df.columns).count(self.target_col) > 1:

            self._add_error(f"Target column '{self.target_col}' is duplicated.")

            return {}

        target = self.df[self.target_col]

        null_count = int(target.isna().sum())

        if null_count > 0:
            self._add_error(f"Target contains {null_count:,} missing values.")

        valid_target = target.dropna()

        unique_values = valid_target.unique()

        invalid_values = [
            self._to_python(value)
            for value in unique_values
            if isinstance(value, (bool, np.bool_)) or value not in self.target_classes
        ]

        if invalid_values:
            self._add_error(
                f"Unexpected target values: {invalid_values[:10]}. "
                f"Expected: {self.target_classes}."
            )

        n_defaults = int((target == 1).sum())
        n_repaid = int((target == 0).sum())

        valid_count = n_defaults + n_repaid

        default_rate = n_defaults / valid_count if valid_count > 0 else None

        repaid_rate = n_repaid / valid_count if valid_count > 0 else None

        imbalance_ratio = n_repaid / n_defaults if n_defaults > 0 else None

        if valid_count == 0:

            self._add_error("Target contains no valid binary observations.")

        elif n_defaults == 0 or n_repaid == 0:

            self._add_warning("Target contains only one class.")

        return {
            "target_column": self.target_col,
            "n_default": n_defaults,
            "n_repaid": n_repaid,
            "n_null": null_count,
            "valid_samples": valid_count,
            "default_rate": default_rate,
            "repaid_rate": repaid_rate,
            "imbalance_ratio": imbalance_ratio,
            "unique_values": [self._to_python(value) for value in unique_values],
        }

    # ========================================================
    # 6. MISSING VALUE VALIDATION
    # ========================================================

    def check_missing(
        self,
        threshold_warn: float | None = None,
        threshold_error: float | None = None,
    ) -> dict[str, Any]:
        """Analyze missing values across columns."""

        if threshold_warn is None:
            threshold_warn = self.missing_warning_threshold

        if threshold_error is None:
            threshold_error = self.missing_error_threshold

        if not 0 <= threshold_warn <= 1:
            raise ValueError("threshold_warn must be between 0 and 1.")

        if threshold_error is not None:

            if not 0 <= threshold_error <= 1:
                raise ValueError("threshold_error must be between 0 and 1.")

            if threshold_error < threshold_warn:
                raise ValueError(
                    "threshold_error must be greater than "
                    "or equal to threshold_warn."
                )

        if self.df.empty:
            return {
                "total_columns": len(self.df.columns),
                "columns_with_missing": 0,
                "columns_above_warning_threshold": 0,
                "columns_above_error_threshold": 0,
                "total_missing_values": 0,
                "missing_percentage": 0.0,
                "top_missing": {},
                "columns_all_missing": [],
            }

        missing_counts = self.df.isna().sum()

        missing_percentages = missing_counts / len(self.df)

        columns_with_missing = missing_percentages[missing_percentages > 0]

        warning_columns = missing_percentages[missing_percentages > threshold_warn]

        if threshold_error is not None:

            error_columns = missing_percentages[missing_percentages > threshold_error]

        else:

            error_columns = pd.Series(dtype=float)

        if len(warning_columns) > 0:

            self._add_warning(
                f"{len(warning_columns)} columns exceed "
                f"{threshold_warn:.0%} missing values."
            )

        if len(error_columns) > 0:

            self._add_error(
                f"{len(error_columns)} columns exceed "
                f"{threshold_error:.0%} missing values."
            )

        top_missing = (
            missing_percentages[missing_percentages > 0]
            .sort_values(ascending=False)
            .head(15)
        )

        columns_all_missing = (
            missing_percentages[missing_percentages == 1.0].index.astype(str).tolist()
        )

        if columns_all_missing:

            self._add_warning(
                f"{len(columns_all_missing)} columns contain " "only missing values."
            )

        total_cells = len(self.df) * len(self.df.columns)

        total_missing = int(missing_counts.sum())

        missing_percentage = total_missing / total_cells if total_cells > 0 else 0.0

        return {
            "total_columns": int(len(self.df.columns)),
            "columns_with_missing": int(len(columns_with_missing)),
            "columns_above_warning_threshold": int(len(warning_columns)),
            "columns_above_error_threshold": int(len(error_columns)),
            "total_missing_values": total_missing,
            "missing_percentage": float(missing_percentage),
            "top_missing": {
                str(column): float(value) for column, value in top_missing.items()
            },
            "columns_all_missing": columns_all_missing,
        }

    # ========================================================
    # 7. DATA TYPE VALIDATION
    # ========================================================

    def check_dtypes(self) -> dict[str, Any]:
        """Analyze numeric, categorical and other data types."""

        dtype_counts = self.df.dtypes.astype(str).value_counts()

        numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        categorical_columns = self.df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        boolean_columns = self.df.select_dtypes(
            include=["bool", "boolean"]
        ).columns.tolist()

        numeric_columns = [
            column for column in numeric_columns if column not in boolean_columns
        ]

        classified_columns = numeric_columns + categorical_columns + boolean_columns

        other_columns = [
            column for column in self.df.columns if column not in classified_columns
        ]

        return {
            "numeric": len(numeric_columns),
            "categorical": len(categorical_columns),
            "boolean": len(boolean_columns),
            "other": len(other_columns),
            "dtype_distribution": {
                str(dtype): int(count) for dtype, count in dtype_counts.items()
            },
            "numeric_columns": numeric_columns,
            "categorical_columns": categorical_columns,
            "boolean_columns": boolean_columns,
            "other_columns": other_columns,
        }

    # ========================================================
    # 8. DUPLICATE RECORD VALIDATION
    # ========================================================

    def check_duplicates(self) -> dict[str, Any]:
        """Identify completely duplicated records."""

        if self.df.empty:
            return {
                "n_duplicates": 0,
                "duplicate_percentage": 0.0,
            }

        duplicate_count = int(self.df.duplicated().sum())

        duplicate_percentage = duplicate_count / len(self.df)

        if duplicate_count > 0:

            self._add_warning(f"{duplicate_count:,} duplicate rows found.")

        return {
            "n_duplicates": duplicate_count,
            "duplicate_percentage": float(duplicate_percentage),
        }

    # ========================================================
    # 9. APPLICANT ID VALIDATION
    # ========================================================

    def check_id_column(
        self,
        id_col: str | None = None,
    ) -> dict[str, Any]:
        """Validate applicant ID integrity."""

        if id_col is None:
            id_col = self.id_col

        if id_col not in self.df.columns:

            self._add_error(f"ID column '{id_col}' is missing.")

            return {}

        if list(self.df.columns).count(id_col) > 1:

            self._add_error(f"ID column '{id_col}' is duplicated.")

            return {}

        id_series = self.df[id_col]

        null_count = int(id_series.isna().sum())

        unique_count = int(id_series.nunique(dropna=True))

        row_count = len(self.df)

        duplicate_count = row_count - null_count - unique_count

        if null_count > 0:

            self._add_error(
                f"ID column '{id_col}' contains " f"{null_count:,} null values."
            )

        if duplicate_count > 0:

            self._add_error(
                f"ID column '{id_col}' contains "
                f"{duplicate_count:,} duplicate non-null IDs."
            )

        return {
            "column": id_col,
            "n_unique": unique_count,
            "n_rows": int(row_count),
            "n_null": null_count,
            "n_duplicates": int(duplicate_count),
            "unique_ratio": (float(unique_count / row_count) if row_count > 0 else 0.0),
        }

    # ========================================================
    # 10. INFINITE VALUE VALIDATION
    # ========================================================

    def check_infinite_values(self) -> dict[str, Any]:
        """Check numeric columns for positive or negative infinity."""

        numeric_df = self.df.select_dtypes(include=[np.number])

        if numeric_df.empty:
            return {
                "total_infinite_values": 0,
                "columns_with_infinity": {},
            }

        infinite_counts = {}

        for column in numeric_df.columns:

            try:

                values = numeric_df[column].to_numpy(
                    dtype=np.float64,
                    na_value=np.nan,
                )

                count = int(np.isinf(values).sum())

            except (TypeError, ValueError, OverflowError):

                logger.warning(
                    "Unable to inspect infinite values in '%s'.",
                    column,
                )

                continue

            if count > 0:
                infinite_counts[str(column)] = count

        total_infinite = sum(infinite_counts.values())

        if total_infinite > 0:

            self._add_error(
                f"Infinite values found in " f"{len(infinite_counts)} numeric columns."
            )

        return {
            "total_infinite_values": int(total_infinite),
            "columns_with_infinity": infinite_counts,
        }

    # ========================================================
    # 11. CONSTANT COLUMN VALIDATION
    # ========================================================

    def check_constant_columns(self) -> dict[str, Any]:
        """Identify constant or entirely missing columns."""

        constant_columns = []

        for column in self.df.columns:

            if list(self.df.columns).count(column) > 1:
                continue

            unique_count = self.df[column].nunique(dropna=True)

            if unique_count <= 1:
                constant_columns.append(str(column))

        if constant_columns:

            self._add_warning(
                f"{len(constant_columns)} constant or "
                "entirely missing columns detected."
            )

        return {
            "n_constant_columns": len(constant_columns),
            "constant_columns": constant_columns,
        }

    # ========================================================
    # 12. RUN ALL VALIDATION CHECKS
    # ========================================================

    def run_all(self) -> dict[str, Any]:
        """Execute all validation checks."""

        self.errors = []
        self.warnings = []

        console.print("\n[bold cyan]DATA QUALITY VALIDATION[/bold cyan]\n")

        results = {
            "shape": self.check_shape(),
            "columns": self.check_columns(),
            "target": self.check_target(),
            "missing": self.check_missing(),
            "dtypes": self.check_dtypes(),
            "duplicates": self.check_duplicates(),
            "id_column": self.check_id_column(),
            "infinite_values": self.check_infinite_values(),
            "constant_columns": self.check_constant_columns(),
        }

        results["errors"] = self.errors.copy()
        results["warnings"] = self.warnings.copy()

        results["validation_passed"] = len(self.errors) == 0

        results["n_errors"] = len(self.errors)
        results["n_warnings"] = len(self.warnings)

        self._display(results)

        return results

    # ========================================================
    # 13. DISPLAY VALIDATION REPORT
    # ========================================================

    def _display(
        self,
        results: dict[str, Any],
    ) -> None:
        """Display a structured validation report."""

        console.print("\n[bold]DATASET OVERVIEW[/bold]")

        shape = results["shape"]

        console.print(
            f"Rows: {shape['rows']:,} | "
            f"Columns: {shape['columns']:,} | "
            f"Memory: {shape['memory_mb']:.2f} MB"
        )

        # Target distribution

        target = results["target"]

        if target:

            table = Table(title="Target Distribution")

            table.add_column("Metric")
            table.add_column("Value", justify="right")

            table.add_row(
                "Defaults (1)",
                f"{target['n_default']:,}",
            )

            table.add_row(
                "Repaid (0)",
                f"{target['n_repaid']:,}",
            )

            table.add_row(
                "Missing",
                f"{target['n_null']:,}",
            )

            default_rate = target["default_rate"]

            table.add_row(
                "Default Rate",
                (f"{default_rate:.2%}" if default_rate is not None else "N/A"),
            )

            console.print(table)

        # Missing values

        missing = results["missing"]

        console.print("\n[bold]MISSING VALUES[/bold]")

        console.print(
            f"Columns with missing values: " f"{missing['columns_with_missing']}"
        )

        console.print(f"Total missing values: " f"{missing['total_missing_values']:,}")

        console.print(f"Missing percentage: " f"{missing['missing_percentage']:.2%}")

        # Data types

        dtypes = results["dtypes"]

        console.print("\n[bold]DATA TYPES[/bold]")

        console.print(
            f"Numeric: {dtypes['numeric']} | "
            f"Categorical: {dtypes['categorical']} | "
            f"Boolean: {dtypes['boolean']} | "
            f"Other: {dtypes['other']}"
        )

        # Duplicates

        duplicates = results["duplicates"]

        console.print("\n[bold]DUPLICATE RECORDS[/bold]")

        console.print(f"Duplicate rows: " f"{duplicates['n_duplicates']:,}")

        # IDs

        id_info = results["id_column"]

        if id_info:

            console.print("\n[bold]APPLICANT ID[/bold]")

            console.print(
                f"Unique IDs: {id_info['n_unique']:,} / " f"{id_info['n_rows']:,}"
            )

            console.print(f"Duplicate IDs: " f"{id_info['n_duplicates']:,}")

        # Infinite values

        infinity = results["infinite_values"]

        console.print("\n[bold]INFINITE VALUES[/bold]")

        console.print(
            f"Total infinite values: " f"{infinity['total_infinite_values']:,}"
        )

        # Constant columns

        constants = results["constant_columns"]

        console.print("\n[bold]CONSTANT COLUMNS[/bold]")

        console.print(f"Constant columns: " f"{constants['n_constant_columns']}")

        # Errors

        if results["errors"]:

            console.print("\n[bold red]VALIDATION ERRORS[/bold red]")

            for error in results["errors"]:
                console.print(f"[red] - {error}[/red]")

        # Warnings

        if results["warnings"]:

            console.print("\n[bold yellow]WARNINGS[/bold yellow]")

            for warning in results["warnings"]:
                console.print(f"[yellow] - {warning}[/yellow]")

        # Final status

        console.print()

        if results["validation_passed"]:

            console.print("[bold green]VALIDATION PASSED[/bold green]")

        else:

            console.print("[bold red]VALIDATION FAILED[/bold red]")

        console.print()


# ============================================================
# 14. COMMAND-LINE ENTRY POINT
# ============================================================


def main() -> None:
    """Load and validate the training dataset."""

    config = load_config()

    df = load_train(config)

    validation_config = config.get(
        "data_validation",
        {},
    )

    validator = DataValidator(
        df=df,
        target_col=config["data"].get(
            "target_column",
            "TARGET",
        ),
        id_col=config["data"].get(
            "id_column",
            "SK_ID_CURR",
        ),
        missing_warning_threshold=validation_config.get(
            "missing_warning_threshold",
            0.30,
        ),
        missing_error_threshold=validation_config.get(
            "missing_error_threshold",
            None,
        ),
        target_classes=validation_config.get(
            "target_classes",
            [0, 1],
        ),
    )

    results = validator.run_all()

    if not results["validation_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format=("%(asctime)s | %(levelname)s | " "%(name)s | %(message)s"),
    )

    main()
