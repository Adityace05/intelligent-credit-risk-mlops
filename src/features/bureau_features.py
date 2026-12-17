"""
Feature engineering for bureau and bureau_balance tables.

Creates customer-level features from:
- bureau.csv
- bureau_balance.csv

Output:
One row per SK_ID_CURR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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


def _validate_dataframe(
    df: pd.DataFrame,
    required_columns: set[str],
    name: str,
) -> None:
    """Validate DataFrame type and required columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name} is missing required columns: " f"{sorted(missing_columns)}"
        )


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate a ratio without producing infinity values."""

    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    result = numerator / (denominator + 1.0)

    return result.replace([np.inf, -np.inf], np.nan)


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
        One row per SK_ID_CURR with aggregated bureau features.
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

    # Work on copies to avoid modifying original DataFrames.
    bureau = bureau.copy()
    bureau_balance = bureau_balance.copy()

    print(f"   Bureau raw: {bureau.shape}")
    print(f"   Bureau balance raw: {bureau_balance.shape}")

    # --------------------------------------------------
    # 1. Validate identifiers
    # --------------------------------------------------

    if bureau["SK_ID_CURR"].isna().any():
        raise ValueError("bureau contains missing SK_ID_CURR values.")

    if bureau["SK_ID_BUREAU"].isna().any():
        raise ValueError("bureau contains missing SK_ID_BUREAU values.")

    if bureau["SK_ID_BUREAU"].duplicated().any():
        raise ValueError(
            "bureau contains duplicate SK_ID_BUREAU values. "
            "Expected one row per bureau loan."
        )

    if bureau_balance["SK_ID_BUREAU"].isna().any():
        raise ValueError("bureau_balance contains missing SK_ID_BUREAU values.")

    # --------------------------------------------------
    # 2. Aggregate bureau_balance
    # --------------------------------------------------

    print("   Aggregating bureau_balance...")

    bb = bureau_balance.copy()

    # Convert status values into numeric delinquency severity.
    #
    # C = Closed account, treated as 0.
    # 0 = No DPD.
    # 1-5 = Increasing delinquency severity.
    # X = Unknown status, kept as NaN.

    status_mapping = {
        "C": 0,
        "0": 0,
        "1": 1,
        "2": 2,
        "3": 3,
        "4": 4,
        "5": 5,
    }

    bb["STATUS_NUM"] = bb["STATUS"].astype("string").str.strip().map(status_mapping)

    # Track unknown statuses separately.
    bb["BB_UNKNOWN_STATUS"] = (bb["STATUS_NUM"].isna()).astype("int8")

    bb_agg = (
        bb.groupby("SK_ID_BUREAU")
        .agg(
            BB_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
            BB_STATUS_MEAN=("STATUS_NUM", "mean"),
            BB_STATUS_MAX=("STATUS_NUM", "max"),
            BB_STATUS_SUM=("STATUS_NUM", "sum"),
            BB_STATUS_STD=("STATUS_NUM", "std"),
            BB_UNKNOWN_STATUS_COUNT=("BB_UNKNOWN_STATUS", "sum"),
        )
        .reset_index()
    )

    bb_agg["BB_IS_DPD"] = (bb_agg["BB_STATUS_MAX"] >= 1).fillna(False).astype("int8")

    bb_agg["BB_IS_SEVERE_DPD"] = (
        (bb_agg["BB_STATUS_MAX"] >= 3).fillna(False).astype("int8")
    )

    # --------------------------------------------------
    # 3. Merge bureau balance features
    # --------------------------------------------------

    bureau = bureau.merge(
        bb_agg,
        on="SK_ID_BUREAU",
        how="left",
        validate="one_to_one",
    )

    # Loans without bureau balance history have zero
    # observed months and zero recorded DPD flags.
    bureau["BB_MONTHS_COUNT"] = bureau["BB_MONTHS_COUNT"].fillna(0)

    bureau["BB_IS_DPD"] = bureau["BB_IS_DPD"].fillna(0)

    bureau["BB_IS_SEVERE_DPD"] = bureau["BB_IS_SEVERE_DPD"].fillna(0)

    bureau["BB_UNKNOWN_STATUS_COUNT"] = bureau["BB_UNKNOWN_STATUS_COUNT"].fillna(0)

    # --------------------------------------------------
    # 4. Bureau-level feature engineering
    # --------------------------------------------------

    print("   Engineering bureau features...")

    # Credit activity flags.
    bureau["CREDIT_ACTIVE_IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype(
        "int8"
    )

    bureau["CREDIT_ACTIVE_IS_CLOSED"] = (bureau["CREDIT_ACTIVE"] == "Closed").astype(
        "int8"
    )

    # Credit type flags.
    bureau["CREDIT_TYPE_IS_CONSUMER"] = (
        bureau["CREDIT_TYPE"] == "Consumer credit"
    ).astype("int8")

    bureau["CREDIT_TYPE_IS_CARD"] = (bureau["CREDIT_TYPE"] == "Credit card").astype(
        "int8"
    )

    bureau["CREDIT_TYPE_IS_MORTGAGE"] = (bureau["CREDIT_TYPE"] == "Mortgage").astype(
        "int8"
    )

    # Overdue flag.
    bureau["IS_OVERDUE"] = (
        pd.to_numeric(
            bureau["CREDIT_DAY_OVERDUE"],
            errors="coerce",
        )
        > 0
    ).astype("int8")

    # Credit debt ratio.
    bureau["AMT_CREDIT_SUM_DEBT_RATIO"] = _safe_ratio(
        bureau["AMT_CREDIT_SUM_DEBT"],
        bureau["AMT_CREDIT_SUM"],
    )

    # Credit overdue ratio.
    bureau["AMT_CREDIT_SUM_OVERDUE_RATIO"] = _safe_ratio(
        bureau["AMT_CREDIT_SUM_OVERDUE"],
        bureau["AMT_CREDIT_SUM"],
    )

    # --------------------------------------------------
    # 5. Aggregate features at customer level
    # --------------------------------------------------

    print("   Aggregating to customer level...")

    bureau_agg = (
        bureau.groupby("SK_ID_CURR")
        .agg(
            # Loan counts
            BUREAU_LOAN_COUNT=("SK_ID_BUREAU", "count"),
            BUREAU_ACTIVE_COUNT=("CREDIT_ACTIVE_IS_ACTIVE", "sum"),
            BUREAU_CLOSED_COUNT=("CREDIT_ACTIVE_IS_CLOSED", "sum"),
            # Credit type counts
            BUREAU_CONSUMER_COUNT=("CREDIT_TYPE_IS_CONSUMER", "sum"),
            BUREAU_CARD_COUNT=("CREDIT_TYPE_IS_CARD", "sum"),
            BUREAU_MORTGAGE_COUNT=("CREDIT_TYPE_IS_MORTGAGE", "sum"),
            # Overdue counts
            BUREAU_OVERDUE_COUNT=("IS_OVERDUE", "sum"),
            # Credit amounts
            BUREAU_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
            BUREAU_CREDIT_SUM_MAX=("AMT_CREDIT_SUM", "max"),
            BUREAU_CREDIT_SUM_SUM=("AMT_CREDIT_SUM", "sum"),
            BUREAU_CREDIT_SUM_STD=("AMT_CREDIT_SUM", "std"),
            # Debt amounts
            BUREAU_DEBT_MEAN=("AMT_CREDIT_SUM_DEBT", "mean"),
            BUREAU_DEBT_MAX=("AMT_CREDIT_SUM_DEBT", "max"),
            BUREAU_DEBT_SUM=("AMT_CREDIT_SUM_DEBT", "sum"),
            # Overdue amounts
            BUREAU_OVERDUE_MEAN=("AMT_CREDIT_SUM_OVERDUE", "mean"),
            BUREAU_OVERDUE_MAX=("AMT_CREDIT_SUM_OVERDUE", "max"),
            BUREAU_OVERDUE_SUM=("AMT_CREDIT_SUM_OVERDUE", "sum"),
            # Days overdue
            BUREAU_DAYS_OVERDUE_MEAN=("CREDIT_DAY_OVERDUE", "mean"),
            BUREAU_DAYS_OVERDUE_MAX=("CREDIT_DAY_OVERDUE", "max"),
            # Credit history duration
            BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
            BUREAU_DAYS_CREDIT_MIN=("DAYS_CREDIT", "min"),
            BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
            # Credit end dates
            BUREAU_DAYS_CREDIT_ENDDATE_MEAN=(
                "DAYS_CREDIT_ENDDATE",
                "mean",
            ),
            BUREAU_DAYS_ENDDATE_FACT_MEAN=(
                "DAYS_ENDDATE_FACT",
                "mean",
            ),
            BUREAU_DAYS_CREDIT_UPDATE_MEAN=(
                "DAYS_CREDIT_UPDATE",
                "mean",
            ),
            # Credit ratios
            BUREAU_DEBT_RATIO_MEAN=(
                "AMT_CREDIT_SUM_DEBT_RATIO",
                "mean",
            ),
            BUREAU_OVERDUE_RATIO_MEAN=(
                "AMT_CREDIT_SUM_OVERDUE_RATIO",
                "mean",
            ),
            BUREAU_OVERDUE_RATIO_MAX=(
                "AMT_CREDIT_SUM_OVERDUE_RATIO",
                "max",
            ),
            # Bureau balance history
            BB_STATUS_MEAN_AGG=("BB_STATUS_MEAN", "mean"),
            BB_STATUS_MAX_AGG=("BB_STATUS_MAX", "max"),
            BB_DPD_COUNT=("BB_IS_DPD", "sum"),
            BB_SEVERE_DPD_COUNT=("BB_IS_SEVERE_DPD", "sum"),
            BB_UNKNOWN_STATUS_TOTAL=(
                "BB_UNKNOWN_STATUS_COUNT",
                "sum",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # 6. Derived customer-level features
    # --------------------------------------------------

    bureau_agg["BUREAU_ACTIVE_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_ACTIVE_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BUREAU_OVERDUE_RATIO_COUNT"] = _safe_ratio(
        bureau_agg["BUREAU_OVERDUE_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    bureau_agg["BUREAU_AVG_DEBT_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_DEBT_SUM"],
        bureau_agg["BUREAU_CREDIT_SUM_SUM"],
    )

    bureau_agg["BUREAU_AVG_OVERDUE_RATIO"] = _safe_ratio(
        bureau_agg["BUREAU_OVERDUE_SUM"],
        bureau_agg["BUREAU_CREDIT_SUM_SUM"],
    )

    bureau_agg["BUREAU_DPD_RATIO"] = _safe_ratio(
        bureau_agg["BB_DPD_COUNT"],
        bureau_agg["BUREAU_LOAN_COUNT"],
    )

    # --------------------------------------------------
    # 7. Final validation
    # --------------------------------------------------

    if bureau_agg["SK_ID_CURR"].duplicated().any():
        raise RuntimeError("Duplicate SK_ID_CURR values found after aggregation.")

    feature_columns = [col for col in bureau_agg.columns if col != "SK_ID_CURR"]

    # Replace infinite values with NaN.
    bureau_agg[feature_columns] = bureau_agg[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    print(f"   Final bureau features: {bureau_agg.shape}")

    return bureau_agg
