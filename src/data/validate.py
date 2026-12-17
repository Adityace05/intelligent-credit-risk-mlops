"""
Data validation module for the Home Credit Default Risk dataset.

Validates:
    - Dataset structure and dimensions
    - Column names and duplicates
    - Target values and class distribution
    - Missing values
    - Data types
    - Duplicate records
    - Applicant ID integrity
    - Infinite numeric values
    - Constant and entirely missing columns

Produces a structured validation report through run_all().
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from rich.console import Console
from rich.table import Table

from src.data.load import load_train, load_config

# =========================================================
# LOGGING AND DISPLAY
# =========================================================

logger = logging.getLogger(__name__)

console = Console()


# =========================================================
# DATA VALIDATOR
# =========================================================


class DataValidator:
    """
    Validate data quality and structural integrity.

    Parameters
    ----------
    df:
        Input DataFrame.

    target_col:
        Binary target column.

    id_col:
        Unique applicant identifier.

    missing_warning_threshold:
        Missing percentage above which a warning is generated.

    missing_error_threshold:
        Missing percentage above which an error is generated.
        Defaults to None because high missingness is common
        in the Home Credit dataset.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str = "TARGET",
        id_col: str = "SK_ID_CURR",
        missing_warning_threshold: float = 0.30,
        missing_error_threshold: float | None = None,
    ) -> None:

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input data must be a pandas DataFrame.")

        self.df = df

        self.target_col = target_col
        self.id_col = id_col

        self.missing_warning_threshold = float(missing_warning_threshold)

        self.missing_error_threshold = (
            float(missing_error_threshold)
            if missing_error_threshold is not None
            else None
        )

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

        self.errors: list[str] = []
        self.warnings: list[str] = []

    # =====================================================
    # HELPERS
    # =====================================================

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
        """Convert NumPy scalar values into native Python values."""

        if isinstance(value, np.generic):
            return value.item()

        return value

    # =====================================================
    # SHAPE VALIDATION
    # =====================================================

    def check_shape(self) -> dict[str, Any]:
        """Return dataset dimensions and memory usage."""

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

        if rows == 0:
            self._add_error("Dataset contains no observations.")

        return result

    # =====================================================
    # COLUMN VALIDATION
    # =====================================================

    def check_columns(self) -> dict[str, Any]:
        """Validate column names and duplicates."""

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

    # =====================================================
    # TARGET VALIDATION
    # =====================================================

    def check_target(self) -> dict[str, Any]:
        """Validate target values and class distribution."""

        if self.target_col not in self.df.columns:

            self._add_error(f"Target column '{self.target_col}' is missing.")

            return {}

        if self.df.empty:
            return {}

        # Duplicate column names can make this selection
        # return a DataFrame instead of a Series.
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
            self._to_python(value) for value in unique_values if value not in (0, 1)
        ]

        if invalid_values:
            self._add_error(
                "Target contains values other than 0 and 1: " f"{invalid_values[:10]}"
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

        elif default_rate is not None and default_rate > 0.5:

            self._add_warning(f"High default rate detected: {default_rate:.2%}")

        return {
            "target_column": self.target_col,
            "n_default": n_defaults,
            "n_repaid": n_repaid,
            "n_null": null_count,
            "valid_samples": valid_count,
            "default_rate": (float(default_rate) if default_rate is not None else None),
            "repaid_rate": (float(repaid_rate) if repaid_rate is not None else None),
            "imbalance_ratio": (
                float(imbalance_ratio) if imbalance_ratio is not None else None
            ),
            "unique_values": [self._to_python(value) for value in unique_values],
        }

    # =====================================================
    # MISSING VALUE VALIDATION
    # =====================================================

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

        if threshold_error is not None and not 0 <= threshold_error <= 1:
            raise ValueError("threshold_error must be between 0 and 1.")

        if threshold_error is not None and threshold_error < threshold_warn:
            raise ValueError(
                "threshold_error must be greater than " "or equal to threshold_warn."
            )

        if self.df.empty:

            return {
                "total_columns": int(len(self.df.columns)),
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

    # =====================================================
    # DATA TYPE VALIDATION
    # =====================================================

    def check_dtypes(self) -> dict[str, Any]:
        """Analyze numeric, categorical and other data types."""

        dtype_counts = self.df.dtypes.astype(str).value_counts()

        numeric_columns = self.df.select_dtypes(include=[np.number]).columns.tolist()

        categorical_columns = self.df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        boolean_columns = self.df.select_dtypes(include=["bool"]).columns.tolist()

        numeric_columns = [
            column for column in numeric_columns if column not in boolean_columns
        ]

        other_columns = [
            column
            for column in self.df.columns
            if column not in (numeric_columns + categorical_columns + boolean_columns)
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

    # =====================================================
    # DUPLICATE VALIDATION
    # =====================================================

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

    # =====================================================
    # ID VALIDATION
    # =====================================================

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
            "unique_ratio": float(unique_count / row_count if row_count > 0 else 0.0),
        }

    # =====================================================
    # INFINITE VALUE VALIDATION
    # =====================================================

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

            series = numeric_df[column]

            try:

                count = int(
                    np.isinf(
                        series.to_numpy(
                            dtype=np.float64,
                            na_value=np.nan,
                        )
                    ).sum()
                )

            except (TypeError, ValueError, OverflowError):

                logger.warning(
                    "Could not inspect infinite values in column '%s'.",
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

    # =====================================================
    # CONSTANT COLUMN VALIDATION
    # =====================================================

    def check_constant_columns(self) -> dict[str, Any]:
        """
        Identify columns containing only one distinct value.

        Missing values are excluded when calculating
        distinct values.
        """

        constant_columns = []

        for column in self.df.columns:

            # Avoid ambiguous selections when column names
            # are duplicated.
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

    # =====================================================
    # RUN ALL CHECKS
    # =====================================================

    def run_all(self) -> dict[str, Any]:
        """
        Execute all validation checks.

        Resets previous errors and warnings on each call.
        """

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

    # =====================================================
    # DISPLAY REPORT
    # =====================================================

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

        # -------------------------------------------------
        # Target Distribution
        # -------------------------------------------------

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

            table.add_row(
                "Default Rate",
                (
                    f"{target['default_rate']:.2%}"
                    if target["default_rate"] is not None
                    else "N/A"
                ),
            )

            console.print(table)

        # -------------------------------------------------
        # Missing Values
        # -------------------------------------------------

        missing = results["missing"]

        console.print("\n[bold]MISSING VALUES[/bold]")

        console.print(
            f"Columns with missing values: " f"{missing['columns_with_missing']}"
        )

        console.print(f"Total missing values: " f"{missing['total_missing_values']:,}")

        console.print(f"Missing percentage: " f"{missing['missing_percentage']:.2%}")

        console.print(
            f"Columns above warning threshold: "
            f"{missing['columns_above_warning_threshold']}"
        )

        # -------------------------------------------------
        # Data Types
        # -------------------------------------------------

        dtypes = results["dtypes"]

        console.print("\n[bold]DATA TYPES[/bold]")

        console.print(
            f"Numeric: {dtypes['numeric']} | "
            f"Categorical: {dtypes['categorical']} | "
            f"Boolean: {dtypes['boolean']} | "
            f"Other: {dtypes['other']}"
        )

        # -------------------------------------------------
        # Duplicates
        # -------------------------------------------------

        duplicates = results["duplicates"]

        console.print("\n[bold]DUPLICATE RECORDS[/bold]")

        console.print(f"Duplicate rows: " f"{duplicates['n_duplicates']:,}")

        # -------------------------------------------------
        # Applicant IDs
        # -------------------------------------------------

        id_info = results["id_column"]

        if id_info:

            console.print("\n[bold]APPLICANT ID[/bold]")

            console.print(
                f"Unique IDs: " f"{id_info['n_unique']:,} / " f"{id_info['n_rows']:,}"
            )

            console.print(f"Duplicate IDs: " f"{id_info['n_duplicates']:,}")

        # -------------------------------------------------
        # Infinite Values
        # -------------------------------------------------

        infinity = results["infinite_values"]

        console.print("\n[bold]INFINITE VALUES[/bold]")

        console.print(
            f"Total infinite values: " f"{infinity['total_infinite_values']:,}"
        )

        # -------------------------------------------------
        # Constant Columns
        # -------------------------------------------------

        constants = results["constant_columns"]

        console.print("\n[bold]CONSTANT COLUMNS[/bold]")

        console.print(f"Constant columns: " f"{constants['n_constant_columns']}")

        # -------------------------------------------------
        # Errors
        # -------------------------------------------------

        if results["errors"]:

            console.print("\n[bold red]VALIDATION ERRORS[/bold red]")

            for error in results["errors"]:

                console.print(f"[red] - {error}[/red]")

        # -------------------------------------------------
        # Warnings
        # -------------------------------------------------

        if results["warnings"]:

            console.print("\n[bold yellow]VALIDATION WARNINGS[/bold yellow]")

            for warning in results["warnings"]:

                console.print(f"[yellow] - {warning}[/yellow]")

        # -------------------------------------------------
        # Final Status
        # -------------------------------------------------

        console.print()

        if results["validation_passed"]:

            console.print("[bold green]VALIDATION PASSED[/bold green]")

        else:

            console.print("[bold red]VALIDATION FAILED[/bold red]")

        console.print()


# =========================================================
# CLI ENTRY POINT
# =========================================================


def main() -> None:
    """Run dataset validation from the command line."""

    config = load_config()

    df = load_train(config)

    target_column = config["data"]["target_column"]
    id_column = config["data"]["id_column"]

    validator = DataValidator(
        df=df,
        target_col=target_column,
        id_col=id_column,
    )

    results = validator.run_all()

    if not results["validation_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
