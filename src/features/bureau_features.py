"""
Feature engineering for bureau and bureau_balance tables.

Creates customer-level credit history features from:
    - bureau.csv
    - bureau_balance.csv

Output:
    One row per SK_ID_CURR.

Features include:
    - Active and closed credit counts
    - Credit amount and outstanding debt statistics
    - Overdue amounts and ratios
    - Credit history duration
    - Bureau balance delinquency statistics
    - Unknown and closed account status statistics
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

# =========================================================
# LOGGING
# =========================================================

logger = logging.getLogger(__name__)


# =========================================================
# REQUIRED COLUMNS
# =========================================================

BUREAU_REQUIRED_COLUMNS = {
    "SK_ID_CURR",
    "SK_ID_BUREAU",
    "CREDIT_ACTIVE",
    "CREDIT_TYPE",
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_OVERDUE",
    "DAYS_CREDIT",
    "DAYS_CREDIT_ENDDATE",
    "DAYS_ENDDATE_FACT",
    "DAYS_CREDIT_UPDATE",
}


BUREAU_BALANCE_REQUIRED_COLUMNS = {
    "SK_ID_BUREAU",
    "MONTHS_BALANCE",
    "STATUS",
}


MISSING_CATEGORY = "__MISSING__"


# =========================================================
# NUMERIC COLUMNS
# =========================================================

BUREAU_NUMERIC_COLUMNS = [
    "CREDIT_DAY_OVERDUE",
    "AMT_CREDIT_SUM",
    "AMT_CREDIT_SUM_DEBT",
    "AMT_CREDIT_SUM_OVERDUE",
    "DAYS_CREDIT",
    "DAYS_CREDIT_ENDDATE",
    "DAYS_ENDDATE_FACT",
    "DAYS_CREDIT_UPDATE",
]


# =========================================================
# DATA VALIDATION
# =========================================================


def _validate_dataframe(
    df: pd.DataFrame,
    required_columns: set[str],
    name: str,
) -> None:
    """Validate DataFrame type, emptiness and required columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    if df.empty:
        raise ValueError(f"{name} cannot be empty.")

    if df.columns.duplicated().any():

        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"{name} contains duplicate columns: {duplicates}")

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: " f"{sorted(missing_columns)}"
        )


def _validate_identifiers(
    bureau: pd.DataFrame,
    bureau_balance: pd.DataFrame,
) -> None:
    """Validate bureau identifiers and monthly record uniqueness."""

    if bureau["SK_ID_CURR"].isna().any():
        raise ValueError("bureau contains missing SK_ID_CURR values.")

    if bureau["SK_ID_BUREAU"].isna().any():
        raise ValueError("bureau contains missing SK_ID_BUREAU values.")

    if bureau["SK_ID_BUREAU"].duplicated().any():
        raise ValueError(
            "Duplicate SK_ID_BUREAU values found in bureau. "
            "Expected one row per bureau loan."
        )

    if bureau_balance["SK_ID_BUREAU"].isna().any():
        raise ValueError("bureau_balance contains missing SK_ID_BUREAU values.")

    if bureau_balance["MONTHS_BALANCE"].isna().any():
        raise ValueError("bureau_balance contains missing MONTHS_BALANCE values.")

    duplicate_months = bureau_balance.duplicated(
        subset=[
            "SK_ID_BUREAU",
            "MONTHS_BALANCE",
        ]
    )

    if duplicate_months.any():
        raise ValueError(
            "Duplicate bureau_balance records found for the same "
            "SK_ID_BUREAU and MONTHS_BALANCE."
        )


# =========================================================
# NUMERIC CONVERSION
# =========================================================


def _convert_numeric_columns(
    df: pd.DataFrame,
    columns: list[str],
) -> pd.DataFrame:
    """Convert specified columns to numeric values safely."""

    df = df.copy()

    for column in columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        df[column] = df[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    return df


# =========================================================
# SAFE RATIO
# =========================================================


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """
    Calculate ratios without generating infinity values.

    A zero or missing denominator produces NaN.
    """

    numerator = pd.to_numeric(
        numerator,
        errors="coerce",
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce",
    )

    result = numerator.div(denominator.where(denominator.ne(0)))

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


# =========================================================
# BUREAU BALANCE FEATURES
# =========================================================


def create_bureau_balance_features(
    bureau_balance: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate monthly bureau balance information at loan level.

    Status interpretation:
        0-5: Repayment status / delinquency severity.
        C: Closed account.
        X: Unknown status.

    C and X are not treated as delinquency levels.
    """

    _validate_dataframe(
        bureau_balance,
        BUREAU_BALANCE_REQUIRED_COLUMNS,
        "bureau_balance",
    )

    bb = bureau_balance.copy()

    # -----------------------------------------------------
    # Normalize status values
    # -----------------------------------------------------

    bb["STATUS"] = bb["STATUS"].astype("string").str.strip().str.upper()

    status_mapping = {
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
    }

    bb["STATUS_NUM"] = bb["STATUS"].map(status_mapping)

    # -----------------------------------------------------
    # Status indicators
    # -----------------------------------------------------

    bb["BB_IS_DPD"] = (bb["STATUS_NUM"] >= 1).fillna(False).astype("int8")

    bb["BB_IS_SEVERE_DPD"] = (bb["STATUS_NUM"] >= 3).fillna(False).astype("int8")

    bb["BB_IS_CLOSED"] = (bb["STATUS"] == "C").astype("int8")

    bb["BB_IS_UNKNOWN"] = (
        ~bb["STATUS"].isin(["0", "1", "2", "3", "4", "5", "C"])
    ).astype("int8")

    # -----------------------------------------------------
    # Loan-level aggregation
    # -----------------------------------------------------

    bb_agg = (
        bb.groupby(
            "SK_ID_BUREAU",
            observed=True,
        )
        .agg(
            BB_MONTHS_COUNT=(
                "MONTHS_BALANCE",
                "count",
            ),
            BB_MONTHS_MIN=(
                "MONTHS_BALANCE",
                "min",
            ),
            BB_MONTHS_MAX=(
                "MONTHS_BALANCE",
                "max",
            ),
            BB_STATUS_MEAN=(
                "STATUS_NUM",
                "mean",
            ),
            BB_STATUS_MAX=(
                "STATUS_NUM",
                "max",
            ),
            BB_STATUS_STD=(
                "STATUS_NUM",
                "std",
            ),
            BB_DPD_MONTH_COUNT=(
                "BB_IS_DPD",
                "sum",
            ),
            BB_SEVERE_DPD_MONTH_COUNT=(
                "BB_IS_SEVERE_DPD",
                "sum",
            ),
            BB_CLOSED_MONTH_COUNT=(
                "BB_IS_CLOSED",
                "sum",
            ),
            BB_UNKNOWN_STATUS_COUNT=(
                "BB_IS_UNKNOWN",
                "sum",
            ),
        )
        .reset_index()
    )

    # -----------------------------------------------------
    # Derived loan-level features
    # -----------------------------------------------------

    bb_agg["BB_DPD_MONTH_RATIO"] = _safe_ratio(
        bb_agg["BB_DPD_MONTH_COUNT"],
        bb_agg["BB_MONTHS_COUNT"],
    )

    bb_agg["BB_SEVERE_DPD_MONTH_RATIO"] = _safe_ratio(
        bb_agg["BB_SEVERE_DPD_MONTH_COUNT"],
        bb_agg["BB_MONTHS_COUNT"],
    )

    bb_agg["BB_UNKNOWN_STATUS_RATIO"] = _safe_ratio(
        bb_agg["BB_UNKNOWN_STATUS_COUNT"],
        bb_agg["BB_MONTHS_COUNT"],
    )

    bb_agg["BB_HAS_DPD"] = (bb_agg["BB_DPD_MONTH_COUNT"] > 0).astype("int8")

    bb_agg["BB_HAS_SEVERE_DPD"] = (bb_agg["BB_SEVERE_DPD_MONTH_COUNT"] > 0).astype(
        "int8"
    )

    return bb_agg


# =========================================================
# MAIN BUREAU FEATURE ENGINEERING
# =========================================================


def create_bureau_features(
    bureau: pd.DataFrame,
    bureau_balance: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level bureau features.

    Parameters
    ----------
    bureau:
        Raw bureau.csv DataFrame.

    bureau_balance:
        Raw bureau_balance.csv DataFrame.

    Returns
    -------
    pd.DataFrame
        One row per SK_ID_CURR.
    """

    _validate_dataframe(
        bureau,
        BUREAU_REQUIRED_COLUMNS,
        "bureau",
    )

    _validate_dataframe(
        bureau_balance,
        BUREAU_BALANCE_REQUIRED_COLUMNS,
        "bureau_balance",
    )

    # -----------------------------------------------------
    # Work on copies
    # -----------------------------------------------------

    bureau = bureau.copy()
    bureau_balance = bureau_balance.copy()

    logger.info(
        "Bureau raw shape: %s",
        bureau.shape,
    )

    logger.info(
        "Bureau balance raw shape: %s",
        bureau_balance.shape,
    )

    print(f"   Bureau raw: {bureau.shape}")

    print(f"   Bureau balance raw: {bureau_balance.shape}")

    # -----------------------------------------------------
    # Validate identifiers
    # -----------------------------------------------------

    _validate_identifiers(
        bureau,
        bureau_balance,
    )

    # -----------------------------------------------------
    # Convert numeric columns
    # -----------------------------------------------------

    bureau = _convert_numeric_columns(
        bureau,
        BUREAU_NUMERIC_COLUMNS,
    )

    # -----------------------------------------------------
    # Aggregate bureau balance
    # -----------------------------------------------------

    print("   Aggregating bureau_balance...")

    bb_agg = create_bureau_balance_features(bureau_balance)

    # -----------------------------------------------------
    # Check unmatched bureau balance records
    # -----------------------------------------------------

    bureau_ids = set(bureau["SK_ID_BUREAU"])

    balance_ids = set(bb_agg["SK_ID_BUREAU"])

    unmatched_balance_ids = balance_ids - bureau_ids

    if unmatched_balance_ids:

        logger.warning(
            "%d bureau_balance loan IDs do not exist in bureau.",
            len(unmatched_balance_ids),
        )

    # -----------------------------------------------------
    # Merge bureau balance features
    # -----------------------------------------------------

    bureau = bureau.merge(
        bb_agg,
        on="SK_ID_BUREAU",
        how="left",
        validate="one_to_one",
    )

    # -----------------------------------------------------
    # Missing bureau balance indicators
    # -----------------------------------------------------

    bureau["BB_HAS_HISTORY"] = bureau["BB_MONTHS_COUNT"].notna().astype("int8")

    count_columns = [
        "BB_MONTHS_COUNT",
        "BB_DPD_MONTH_COUNT",
        "BB_SEVERE_DPD_MONTH_COUNT",
        "BB_CLOSED_MONTH_COUNT",
        "BB_UNKNOWN_STATUS_COUNT",
    ]

    for column in count_columns:

        bureau[column] = bureau[column].fillna(0)

    flag_columns = [
        "BB_HAS_DPD",
        "BB_HAS_SEVERE_DPD",
    ]

    for column in flag_columns:

        bureau[column] = bureau[column].fillna(0)

    # -----------------------------------------------------
    # Credit activity features
    # -----------------------------------------------------

    print("   Engineering bureau features...")

    bureau["CREDIT_ACTIVE"] = (
        bureau["CREDIT_ACTIVE"].astype("string").str.strip().str.title()
    )

    bureau["CREDIT_ACTIVE_IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(
        "int8"
    )

    bureau["CREDIT_ACTIVE_IS_CLOSED"] = (bureau["CREDIT_ACTIVE"] == "Closed").astype(
        "int8"
    )

    bureau["CREDIT_ACTIVE_IS_SOLD"] = (bureau["CREDIT_ACTIVE"] == "Sold").astype("int8")

    bureau["CREDIT_ACTIVE_IS_BAD_DEBT"] = (
        bureau["CREDIT_ACTIVE"] == "Bad Debt"
    ).astype("int8")

    # -----------------------------------------------------
    # Credit type features
    # -----------------------------------------------------

    bureau["CREDIT_TYPE"] = bureau["CREDIT_TYPE"].astype("string").str.strip()

    bureau["CREDIT_TYPE_IS_CONSUMER"] = (
        bureau["CREDIT_TYPE"] == "Consumer credit"
    ).astype("int8")

    bureau["CREDIT_TYPE_IS_CARD"] = (bureau["CREDIT_TYPE"] == "Credit card").astype(
        "int8"
    )

    bureau["CREDIT_TYPE_IS_MORTGAGE"] = (bureau["CREDIT_TYPE"] == "Mortgage").astype(
        "int8"
    )

    bureau["CREDIT_TYPE_IS_CAR"] = (bureau["CREDIT_TYPE"] == "Car loan").astype("int8")

    # -----------------------------------------------------
    # Overdue features
    # -----------------------------------------------------

    bureau["IS_OVERDUE"] = (
        (bureau["CREDIT_DAY_OVERDUE"] > 0).fillna(False).astype("int8")
    )

    bureau["IS_SEVERE_OVERDUE"] = (
        (bureau["CREDIT_DAY_OVERDUE"] >= 90).fillna(False).astype("int8")
    )

    # -----------------------------------------------------
    # Credit ratios
    # -----------------------------------------------------

    bureau["AMT_CREDIT_SUM_DEBT_RATIO"] = _safe_ratio(
        bureau["AMT_CREDIT_SUM_DEBT"],
        bureau["AMT_CREDIT_SUM"],
    )

    bureau["AMT_CREDIT_SUM_OVERDUE_RATIO"] = _safe_ratio(
        bureau["AMT_CREDIT_SUM_OVERDUE"],
        bureau["AMT_CREDIT_SUM"],
    )

    bureau["AMT_CREDIT_AVAILABLE"] = (
        bureau["AMT_CREDIT_SUM"] - bureau["AMT_CREDIT_SUM_DEBT"]
    )

    # -----------------------------------------------------
    # Credit history duration
    # -----------------------------------------------------

    bureau["BUREAU_CREDIT_HISTORY_DURATION"] = (
        bureau["DAYS_CREDIT_ENDDATE"] - bureau["DAYS_CREDIT"]
    )

    # -----------------------------------------------------
    # Customer-level aggregation
    # -----------------------------------------------------

    print("   Aggregating to customer level...")

    aggregation = {
        # Loan counts
        "BUREAU_LOAN_COUNT": (
            "SK_ID_BUREAU",
            "count",
        ),
        "BUREAU_ACTIVE_COUNT": (
            "CREDIT_ACTIVE_IS_ACTIVE",
            "sum",
        ),
        "BUREAU_CLOSED_COUNT": (
            "CREDIT_ACTIVE_IS_CLOSED",
            "sum",
        ),
        "BUREAU_SOLD_COUNT": (
            "CREDIT_ACTIVE_IS_SOLD",
            "sum",
        ),
        "BUREAU_BAD_DEBT_COUNT": (
            "CREDIT_ACTIVE_IS_BAD_DEBT",
            "sum",
        ),
        # Credit type counts
        "BUREAU_CONSUMER_COUNT": (
            "CREDIT_TYPE_IS_CONSUMER",
            "sum",
        ),
        "BUREAU_CARD_COUNT": (
            "CREDIT_TYPE_IS_CARD",
            "sum",
        ),
        "BUREAU_MORTGAGE_COUNT": (
            "CREDIT_TYPE_IS_MORTGAGE",
            "sum",
        ),
        "BUREAU_CAR_LOAN_COUNT": (
            "CREDIT_TYPE_IS_CAR",
            "sum",
        ),
        # Overdue counts
        "BUREAU_OVERDUE_COUNT": (
            "IS_OVERDUE",
            "sum",
        ),
        "BUREAU_SEVERE_OVERDUE_COUNT": (
            "IS_SEVERE_OVERDUE",
            "sum",
        ),
        # Credit amounts
        "BUREAU_CREDIT_SUM_MEAN": (
            "AMT_CREDIT_SUM",
            "mean",
        ),
        "BUREAU_CREDIT_SUM_MAX": (
            "AMT_CREDIT_SUM",
            "max",
        ),
        "BUREAU_CREDIT_SUM_MIN": (
            "AMT_CREDIT_SUM",
            "min",
        ),
        "BUREAU_CREDIT_SUM_TOTAL": (
            "AMT_CREDIT_SUM",
            "sum",
        ),
        "BUREAU_CREDIT_SUM_STD": (
            "AMT_CREDIT_SUM",
            "std",
        ),
        # Debt
        "BUREAU_DEBT_MEAN": (
            "AMT_CREDIT_SUM_DEBT",
            "mean",
        ),
        "BUREAU_DEBT_MAX": (
            "AMT_CREDIT_SUM_DEBT",
            "max",
        ),
        "BUREAU_DEBT_TOTAL": (
            "AMT_CREDIT_SUM_DEBT",
            "sum",
        ),
        # Available credit
        "BUREAU_AVAILABLE_CREDIT_TOTAL": (
            "AMT_CREDIT_AVAILABLE",
            "sum",
        ),
        # Overdue amounts
        "BUREAU_OVERDUE_MEAN": (
            "AMT_CREDIT_SUM_OVERDUE",
            "mean",
        ),
        "BUREAU_OVERDUE_MAX": (
            "AMT_CREDIT_SUM_OVERDUE",
            "max",
        ),
        "BUREAU_OVERDUE_TOTAL": (
            "AMT_CREDIT_SUM_OVERDUE",
            "sum",
        ),
        # Days overdue
        "BUREAU_DAYS_OVERDUE_MEAN": (
            "CREDIT_DAY_OVERDUE",
            "mean",
        ),
        "BUREAU_DAYS_OVERDUE_MAX": (
            "CREDIT_DAY_OVERDUE",
            "max",
        ),
        # Credit history
        "BUREAU_DAYS_CREDIT_MEAN": (
            "DAYS_CREDIT",
            "mean",
        ),
        "BUREAU_DAYS_CREDIT_MIN": (
            "DAYS_CREDIT",
            "min",
        ),
        "BUREAU_DAYS_CREDIT_MAX": (
            "DAYS_CREDIT",
            "max",
        ),
        "BUREAU_CREDIT_HISTORY_DURATION_MEAN": (
            "BUREAU_CREDIT_HISTORY_DURATION",
            "mean",
        ),
        # Credit end dates
        "BUREAU_DAYS_CREDIT_ENDDATE_MEAN": (
            "DAYS_CREDIT_ENDDATE",
            "mean",
        ),
        "BUREAU_DAYS_ENDDATE_FACT_MEAN": (
            "DAYS_ENDDATE_FACT",
            "mean",
        ),
        "BUREAU_DAYS_CREDIT_UPDATE_MEAN": (
            "DAYS_CREDIT_UPDATE",
            "mean",
        ),
        # Credit ratios
        "BUREAU_DEBT_RATIO_MEAN": (
            "AMT_CREDIT_SUM_DEBT_RATIO",
            "mean",
        ),
        "BUREAU_OVERDUE_RATIO_MEAN": (
            "AMT_CREDIT_SUM_OVERDUE_RATIO",
            "mean",
        ),
        "BUREAU_OVERDUE_RATIO_MAX": (
            "AMT_CREDIT_SUM_OVERDUE_RATIO",
            "max",
        ),
        # Bureau balance
        "BB_MONTHS_COUNT_TOTAL": (
            "BB_MONTHS_COUNT",
            "sum",
        ),
        "BB_STATUS_MEAN_AGG": (
            "BB_STATUS_MEAN",
            "mean",
        ),
        "BB_STATUS_MAX_AGG": (
            "BB_STATUS_MAX",
            "max",
        ),
        "BB_DPD_MONTH_COUNT_TOTAL": (
            "BB_DPD_MONTH_COUNT",
            "sum",
        ),
        "BB_SEVERE_DPD_MONTH_COUNT_TOTAL": (
            "BB_SEVERE_DPD_MONTH_COUNT",
            "sum",
        ),
        "BB_DPD_LOAN_COUNT": (
            "BB_HAS_DPD",
            "sum",
        ),
        "BB_SEVERE_DPD_LOAN_COUNT": (
            "BB_HAS_SEVERE_DPD",
            "sum",
        ),
        "BB_CLOSED_MONTH_COUNT_TOTAL": (
            "BB_CLOSED_MONTH_COUNT",
            "sum",
        ),
        "BB_UNKNOWN_STATUS_COUNT_TOTAL": (
            "BB_UNKNOWN_STATUS_COUNT",
            "sum",
        ),
        "BB_LOAN_HISTORY_COUNT": (
            "BB_HAS_HISTORY",
            "sum",
        ),
    }

    bureau_agg = (
        bureau.groupby(
            "SK_ID_CURR",
            observed=True,
        )
        .agg(**aggregation)
        .reset_index()
    )

    # -----------------------------------------------------
    # Derived customer-level features
    # -----------------------------------------------------

    bureau_agg["BUREAU_ACTIVE_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_ACTIVE_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BUREAU_CLOSED_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_CLOSED_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BUREAU_OVERDUE_LOAN_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_OVERDUE_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BUREAU_SEVERE_OVERDUE_LOAN_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_SEVERE_OVERDUE_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BUREAU_AVG_DEBT_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_DEBT_TOTAL"],
        bureau_agg["BUREAU_CREDIT_SUM_TOTAL"],
    )

    bureau_agg["BUREAU_AVG_OVERDUE_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_OVERDUE_TOTAL"],
        bureau_agg["BUREAU_CREDIT_SUM_TOTAL"],
    )

    bureau_agg["BB_DPD_LOAN_RATIO"] = _safe_ratio(
        bureau_agg["BB_DPD_LOAN_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BB_SEVERE_DPD_LOAN_RATIO"] = _safe_ratio(
        bureau_agg["BB_SEVERE_DPD_LOAN_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BB_DPD_MONTH_RATIO"] = _safe_ratio(
        bureau_agg["BB_DPD_MONTH_COUNT_TOTAL"],
        bureau_agg["BB_MONTHS_COUNT_TOTAL"],
    )

    # -----------------------------------------------------
    # Final validation
    # -----------------------------------------------------

    if bureau_agg["SK_ID_CURR"].duplicated().any():
        raise RuntimeError("Duplicate SK_ID_CURR values found after aggregation.")

    feature_columns = [
        column for column in bureau_agg.columns if column != "SK_ID_CURR"
    ]

    bureau_agg[feature_columns] = bureau_agg[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    logger.info(
        "Bureau feature engineering completed. Output shape: %s",
        bureau_agg.shape,
    )

    print(f"   Final bureau features: {bureau_agg.shape}")

    return bureau_agg
