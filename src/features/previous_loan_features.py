"""
Feature engineering for previous_application table.

Creates customer-level features from previous loan applications.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "SK_ID_CURR",
    "SK_ID_PREV",
    "AMT_APPLICATION",
    "AMT_CREDIT",
    "AMT_GOODS_PRICE",
    "AMT_DOWN_PAYMENT",
    "AMT_ANNUITY",
    "NAME_CONTRACT_STATUS",
    "NAME_CONTRACT_TYPE",
    "CODE_REJECT_REASON",
    "NAME_PAYMENT_TYPE",
    "DAYS_DECISION",
    "RATE_DOWN_PAYMENT",
    "RATE_INTEREST_PRIMARY",
}


def _validate_input(prev: pd.DataFrame) -> None:
    """Validate the previous_application DataFrame."""

    if not isinstance(prev, pd.DataFrame):
        raise TypeError("prev must be a pandas DataFrame.")

    missing_columns = REQUIRED_COLUMNS - set(prev.columns)

    if missing_columns:
        raise ValueError(
            "previous_application is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if prev["SK_ID_CURR"].isna().any():
        raise ValueError("previous_application contains missing SK_ID_CURR values.")

    if prev["SK_ID_PREV"].isna().any():
        raise ValueError("previous_application contains missing SK_ID_PREV values.")

    if prev["SK_ID_PREV"].duplicated().any():
        raise ValueError(
            "Duplicate SK_ID_PREV values found. "
            "Expected one row per previous application."
        )


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate ratios safely, preserving undefined values as NaN."""

    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    result = numerator / denominator.replace(0, np.nan)

    return result.replace([np.inf, -np.inf], np.nan)


def create_previous_loan_features(
    prev: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level previous application features.

    Parameters
    ----------
    prev:
        Raw previous_application.csv DataFrame.

    Returns
    -------
    pd.DataFrame
        One row per SK_ID_CURR with aggregated features.
    """

    _validate_input(prev)

    prev = prev.copy()

    print(f"   Previous applications raw: {prev.shape}")

    # --------------------------------------------------
    # 1. Numeric conversion
    # --------------------------------------------------

    numeric_columns = [
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "AMT_GOODS_PRICE",
        "AMT_DOWN_PAYMENT",
        "AMT_ANNUITY",
        "DAYS_DECISION",
        "RATE_DOWN_PAYMENT",
        "RATE_INTEREST_PRIMARY",
    ]

    for column in numeric_columns:
        prev[column] = pd.to_numeric(
            prev[column],
            errors="coerce",
        )

    # --------------------------------------------------
    # 2. Numeric ratios
    # --------------------------------------------------

    prev["APPLICATION_CREDIT_RATIO"] = _safe_ratio(
        prev["AMT_APPLICATION"],
        prev["AMT_CREDIT"],
    )

    prev["CREDIT_GOODS_RATIO"] = _safe_ratio(
        prev["AMT_CREDIT"],
        prev["AMT_GOODS_PRICE"],
    )

    prev["DOWN_PAYMENT_RATIO"] = _safe_ratio(
        prev["AMT_DOWN_PAYMENT"],
        prev["AMT_CREDIT"],
    )

    prev["CREDIT_ANNUITY_RATIO"] = _safe_ratio(
        prev["AMT_CREDIT"],
        prev["AMT_ANNUITY"],
    )

    # --------------------------------------------------
    # 3. Application status flags
    # --------------------------------------------------

    status = prev["NAME_CONTRACT_STATUS"]

    prev["STATUS_APPROVED"] = (status == "Approved").astype("int8")

    prev["STATUS_REFUSED"] = (status == "Refused").astype("int8")

    prev["STATUS_CANCELED"] = (status == "Canceled").astype("int8")

    prev["STATUS_UNUSED"] = (status == "Unused offer").astype("int8")

    # --------------------------------------------------
    # 4. Contract type flags
    # --------------------------------------------------

    contract_type = prev["NAME_CONTRACT_TYPE"]

    prev["IS_CONSUMER_LOANS"] = (contract_type == "Consumer loans").astype("int8")

    prev["IS_CASH_LOANS"] = (contract_type == "Cash loans").astype("int8")

    prev["IS_REVOLVING_LOANS"] = (contract_type == "Revolving loans").astype("int8")

    # --------------------------------------------------
    # 5. Payment and rejection features
    # --------------------------------------------------

    # XAP means no rejection reason was applicable.
    # Missing reasons are not automatically considered rejected.

    reject_reason = prev["CODE_REJECT_REASON"]

    prev["IS_REFUSED_REASON"] = (
        reject_reason.notna() & reject_reason.ne("XAP")
    ).astype("int8")

    prev["IS_PAYMENT_OK"] = (
        prev["NAME_PAYMENT_TYPE"] == "Cash through the bank"
    ).astype("int8")

    # --------------------------------------------------
    # 6. Customer-level aggregation
    # --------------------------------------------------

    print("   Aggregating to customer level...")

    prev_agg = (
        prev.groupby("SK_ID_CURR")
        .agg(
            # Application counts
            PREV_APP_COUNT=("SK_ID_PREV", "count"),
            PREV_APPROVED_COUNT=("STATUS_APPROVED", "sum"),
            PREV_REFUSED_COUNT=("STATUS_REFUSED", "sum"),
            PREV_CANCELED_COUNT=("STATUS_CANCELED", "sum"),
            PREV_UNUSED_COUNT=("STATUS_UNUSED", "sum"),
            # Contract type counts
            PREV_CONSUMER_COUNT=("IS_CONSUMER_LOANS", "sum"),
            PREV_CASH_COUNT=("IS_CASH_LOANS", "sum"),
            PREV_REVOLVING_COUNT=("IS_REVOLVING_LOANS", "sum"),
            # Application amounts
            PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
            PREV_AMT_APPLICATION_MAX=("AMT_APPLICATION", "max"),
            PREV_AMT_APPLICATION_SUM=("AMT_APPLICATION", "sum"),
            # Credit amounts
            PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
            PREV_AMT_CREDIT_MAX=("AMT_CREDIT", "max"),
            PREV_AMT_CREDIT_SUM=("AMT_CREDIT", "sum"),
            # Annuity amounts
            PREV_AMT_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
            PREV_AMT_ANNUITY_MAX=("AMT_ANNUITY", "max"),
            # Goods and down payment
            PREV_AMT_GOODS_MEAN=("AMT_GOODS_PRICE", "mean"),
            PREV_AMT_GOODS_MAX=("AMT_GOODS_PRICE", "max"),
            PREV_AMT_DOWN_PAYMENT_MEAN=("AMT_DOWN_PAYMENT", "mean"),
            # Ratios
            PREV_CREDIT_RATIO_MEAN=("APPLICATION_CREDIT_RATIO", "mean"),
            PREV_CREDIT_GOODS_RATIO_MEAN=("CREDIT_GOODS_RATIO", "mean"),
            PREV_DOWN_PAYMENT_RATIO_MEAN=("DOWN_PAYMENT_RATIO", "mean"),
            PREV_CREDIT_ANNUITY_RATIO_MEAN=("CREDIT_ANNUITY_RATIO", "mean"),
            # Decision history
            PREV_DAYS_DECISION_MEAN=("DAYS_DECISION", "mean"),
            PREV_DAYS_DECISION_MIN=("DAYS_DECISION", "min"),
            PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
            # Interest rates
            PREV_RATE_DOWN_PAYMENT_MEAN=("RATE_DOWN_PAYMENT", "mean"),
            PREV_RATE_INTEREST_MEAN=("RATE_INTEREST_PRIMARY", "mean"),
            # Payment and rejection history
            PREV_PAYMENT_OK_COUNT=("IS_PAYMENT_OK", "sum"),
            PREV_REFUSED_REASON_COUNT=("IS_REFUSED_REASON", "sum"),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # 7. Derived features
    # --------------------------------------------------

    prev_agg["PREV_APPROVAL_RATE"] = _safe_ratio(
        prev_agg["PREV_APPROVED_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_REFUSAL_RATE"] = _safe_ratio(
        prev_agg["PREV_REFUSED_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_CANCEL_RATE"] = _safe_ratio(
        prev_agg["PREV_CANCELED_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_CREDIT_APPLICATION_RATIO"] = _safe_ratio(
        prev_agg["PREV_AMT_CREDIT_SUM"],
        prev_agg["PREV_AMT_APPLICATION_SUM"],
    )

    prev_agg["PREV_PAYMENT_OK_RATE"] = _safe_ratio(
        prev_agg["PREV_PAYMENT_OK_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    # --------------------------------------------------
    # 8. Final validation
    # --------------------------------------------------

    if prev_agg["SK_ID_CURR"].duplicated().any():
        raise RuntimeError("Duplicate SK_ID_CURR values found after aggregation.")

    feature_columns = [column for column in prev_agg.columns if column != "SK_ID_CURR"]

    prev_agg[feature_columns] = prev_agg[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    print(f"   Final previous_application features: " f"{prev_agg.shape}")

    return prev_agg
