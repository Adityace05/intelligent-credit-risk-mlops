"""
Feature engineering for Home Credit previous_application table.

Creates customer-level features from previous loan applications.

Output:
    One row per SK_ID_CURR.

Feature groups:
    1. Previous application counts
    2. Approval and rejection history
    3. Contract type information
    4. Financial amounts and ratios
    5. Application recency
    6. Interest and down-payment information
    7. Missing-value indicators
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =========================================================
# CONSTANTS
# =========================================================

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

NUMERIC_COLUMNS = [
    "AMT_APPLICATION",
    "AMT_CREDIT",
    "AMT_GOODS_PRICE",
    "AMT_DOWN_PAYMENT",
    "AMT_ANNUITY",
    "DAYS_DECISION",
    "RATE_DOWN_PAYMENT",
    "RATE_INTEREST_PRIMARY",
]


# =========================================================
# VALIDATION
# =========================================================


def _validate_input(
    prev: pd.DataFrame,
) -> None:
    """Validate the previous_application DataFrame."""

    if not isinstance(prev, pd.DataFrame):
        raise TypeError("prev must be a pandas DataFrame.")

    if prev.empty:
        raise ValueError("previous_application DataFrame is empty.")

    if prev.columns.duplicated().any():

        duplicates = prev.columns[prev.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate column names detected: {duplicates}")

    missing_columns = REQUIRED_COLUMNS - set(prev.columns)

    if missing_columns:
        raise ValueError(
            "previous_application is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    for column in ["SK_ID_CURR", "SK_ID_PREV"]:

        if prev[column].isna().any():
            raise ValueError(
                f"previous_application contains missing values in {column}."
            )

        numeric_ids = pd.to_numeric(
            prev[column],
            errors="coerce",
        )

        if numeric_ids.isna().any():
            raise ValueError(
                f"previous_application contains non-numeric {column} values."
            )

        values = numeric_ids.to_numpy(dtype=np.float64)

        if not np.isfinite(values).all():
            raise ValueError(f"previous_application contains infinite {column} values.")

        if not np.equal(values, np.floor(values)).all():
            raise ValueError(
                f"previous_application contains non-integer {column} values."
            )

    if prev["SK_ID_PREV"].duplicated().any():
        raise ValueError(
            "Duplicate SK_ID_PREV values found. "
            "Expected one row per previous application."
        )


# =========================================================
# NUMERIC CONVERSION
# =========================================================


def _convert_numeric_columns(
    prev: pd.DataFrame,
) -> pd.DataFrame:
    """Convert financial and date columns to numeric safely."""

    prev = prev.copy()

    for column in NUMERIC_COLUMNS:

        prev[column] = pd.to_numeric(
            prev[column],
            errors="coerce",
        )

        prev[column] = prev[column].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    return prev


# =========================================================
# SAFE RATIO
# =========================================================


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate ratios safely, preserving undefined values as NaN."""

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
# APPLICATION-LEVEL FEATURE ENGINEERING
# =========================================================


def _create_application_features(
    prev: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create application-level features before customer aggregation.

    Does not modify the input DataFrame.
    """

    prev = prev.copy()

    # -----------------------------------------------------
    # 1. Normalize categorical values
    # -----------------------------------------------------

    categorical_columns = [
        "NAME_CONTRACT_STATUS",
        "NAME_CONTRACT_TYPE",
        "CODE_REJECT_REASON",
        "NAME_PAYMENT_TYPE",
    ]

    for column in categorical_columns:

        prev[column] = prev[column].astype("string").str.strip()

    status = prev["NAME_CONTRACT_STATUS"].str.lower()

    contract_type = prev["NAME_CONTRACT_TYPE"].str.lower()

    payment_type = prev["NAME_PAYMENT_TYPE"].str.lower()

    reject_reason = prev["CODE_REJECT_REASON"].str.upper()

    # -----------------------------------------------------
    # 2. Financial ratios
    # -----------------------------------------------------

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

    prev["APPLICATION_GOODS_RATIO"] = _safe_ratio(
        prev["AMT_APPLICATION"],
        prev["AMT_GOODS_PRICE"],
    )

    # -----------------------------------------------------
    # 3. Contract status indicators
    # -----------------------------------------------------

    prev["STATUS_APPROVED"] = (status == "approved").fillna(False).astype("int8")

    prev["STATUS_REFUSED"] = (status == "refused").fillna(False).astype("int8")

    prev["STATUS_CANCELED"] = (status == "canceled").fillna(False).astype("int8")

    prev["STATUS_UNUSED"] = (status == "unused offer").fillna(False).astype("int8")

    known_statuses = [
        "approved",
        "refused",
        "canceled",
        "unused offer",
    ]

    prev["STATUS_OTHER"] = (
        (status.notna() & ~status.isin(known_statuses)).fillna(False).astype("int8")
    )

    # -----------------------------------------------------
    # 4. Contract type indicators
    # -----------------------------------------------------

    prev["IS_CONSUMER_LOANS"] = (
        (contract_type == "consumer loans").fillna(False).astype("int8")
    )

    prev["IS_CASH_LOANS"] = (
        (contract_type == "cash loans").fillna(False).astype("int8")
    )

    prev["IS_REVOLVING_LOANS"] = (
        (contract_type == "revolving loans").fillna(False).astype("int8")
    )

    # -----------------------------------------------------
    # 5. Payment and rejection indicators
    # -----------------------------------------------------

    prev["IS_REFUSED_REASON"] = (
        (reject_reason.notna() & reject_reason.ne("XAP")).fillna(False).astype("int8")
    )

    prev["IS_PAYMENT_OK"] = (
        (payment_type == "cash through the bank").fillna(False).astype("int8")
    )

    # -----------------------------------------------------
    # 6. Approved application financial features
    # -----------------------------------------------------

    approved_mask = status.eq("approved").fillna(False)

    prev["APPROVED_CREDIT_AMOUNT"] = prev["AMT_CREDIT"].where(approved_mask)

    prev["APPROVED_APPLICATION_AMOUNT"] = prev["AMT_APPLICATION"].where(approved_mask)

    prev["APPROVED_ANNUITY_AMOUNT"] = prev["AMT_ANNUITY"].where(approved_mask)

    # -----------------------------------------------------
    # 7. Application recency
    # -----------------------------------------------------

    # DAYS_DECISION is normally negative.
    # A value closer to zero represents a more recent application.

    prev["DAYS_SINCE_PREVIOUS_APPLICATION"] = prev["DAYS_DECISION"].abs()

    return prev


# =========================================================
# CUSTOMER-LEVEL FEATURE ENGINEERING
# =========================================================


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
        One row per SK_ID_CURR.
    """

    _validate_input(prev)

    prev = _convert_numeric_columns(prev)

    logger.info(
        "Previous applications raw shape: %s",
        prev.shape,
    )

    # -----------------------------------------------------
    # 1. Application-level features
    # -----------------------------------------------------

    prev = _create_application_features(prev)

    # -----------------------------------------------------
    # 2. Customer-level aggregation
    # -----------------------------------------------------

    logger.info("Aggregating previous applications by customer.")

    grouped = prev.groupby(
        "SK_ID_CURR",
        observed=True,
    )

    aggregation = {
        # Application counts
        "PREV_APP_COUNT": (
            "SK_ID_PREV",
            "count",
        ),
        "PREV_APPROVED_COUNT": (
            "STATUS_APPROVED",
            "sum",
        ),
        "PREV_REFUSED_COUNT": (
            "STATUS_REFUSED",
            "sum",
        ),
        "PREV_CANCELED_COUNT": (
            "STATUS_CANCELED",
            "sum",
        ),
        "PREV_UNUSED_COUNT": (
            "STATUS_UNUSED",
            "sum",
        ),
        "PREV_OTHER_STATUS_COUNT": (
            "STATUS_OTHER",
            "sum",
        ),
        # Contract type counts
        "PREV_CONSUMER_COUNT": (
            "IS_CONSUMER_LOANS",
            "sum",
        ),
        "PREV_CASH_COUNT": (
            "IS_CASH_LOANS",
            "sum",
        ),
        "PREV_REVOLVING_COUNT": (
            "IS_REVOLVING_LOANS",
            "sum",
        ),
        # Application amounts
        "PREV_AMT_APPLICATION_MEAN": (
            "AMT_APPLICATION",
            "mean",
        ),
        "PREV_AMT_APPLICATION_MAX": (
            "AMT_APPLICATION",
            "max",
        ),
        "PREV_AMT_APPLICATION_MIN": (
            "AMT_APPLICATION",
            "min",
        ),
        "PREV_AMT_APPLICATION_SUM": (
            "AMT_APPLICATION",
            lambda x: x.sum(min_count=1),
        ),
        # Credit amounts
        "PREV_AMT_CREDIT_MEAN": (
            "AMT_CREDIT",
            "mean",
        ),
        "PREV_AMT_CREDIT_MAX": (
            "AMT_CREDIT",
            "max",
        ),
        "PREV_AMT_CREDIT_MIN": (
            "AMT_CREDIT",
            "min",
        ),
        "PREV_AMT_CREDIT_SUM": (
            "AMT_CREDIT",
            lambda x: x.sum(min_count=1),
        ),
        # Annuity amounts
        "PREV_AMT_ANNUITY_MEAN": (
            "AMT_ANNUITY",
            "mean",
        ),
        "PREV_AMT_ANNUITY_MAX": (
            "AMT_ANNUITY",
            "max",
        ),
        # Goods and down payment
        "PREV_AMT_GOODS_MEAN": (
            "AMT_GOODS_PRICE",
            "mean",
        ),
        "PREV_AMT_GOODS_MAX": (
            "AMT_GOODS_PRICE",
            "max",
        ),
        "PREV_AMT_DOWN_PAYMENT_MEAN": (
            "AMT_DOWN_PAYMENT",
            "mean",
        ),
        "PREV_AMT_DOWN_PAYMENT_SUM": (
            "AMT_DOWN_PAYMENT",
            lambda x: x.sum(min_count=1),
        ),
        # Financial ratios
        "PREV_APPLICATION_CREDIT_RATIO_MEAN": (
            "APPLICATION_CREDIT_RATIO",
            "mean",
        ),
        "PREV_CREDIT_GOODS_RATIO_MEAN": (
            "CREDIT_GOODS_RATIO",
            "mean",
        ),
        "PREV_DOWN_PAYMENT_RATIO_MEAN": (
            "DOWN_PAYMENT_RATIO",
            "mean",
        ),
        "PREV_CREDIT_ANNUITY_RATIO_MEAN": (
            "CREDIT_ANNUITY_RATIO",
            "mean",
        ),
        "PREV_APPLICATION_GOODS_RATIO_MEAN": (
            "APPLICATION_GOODS_RATIO",
            "mean",
        ),
        # Decision history
        "PREV_DAYS_DECISION_MEAN": (
            "DAYS_DECISION",
            "mean",
        ),
        "PREV_DAYS_DECISION_MIN": (
            "DAYS_DECISION",
            "min",
        ),
        "PREV_DAYS_DECISION_MAX": (
            "DAYS_DECISION",
            "max",
        ),
        "PREV_DAYS_SINCE_APPLICATION_MEAN": (
            "DAYS_SINCE_PREVIOUS_APPLICATION",
            "mean",
        ),
        "PREV_DAYS_SINCE_APPLICATION_MIN": (
            "DAYS_SINCE_PREVIOUS_APPLICATION",
            "min",
        ),
        # Interest rates
        "PREV_RATE_DOWN_PAYMENT_MEAN": (
            "RATE_DOWN_PAYMENT",
            "mean",
        ),
        "PREV_RATE_INTEREST_MEAN": (
            "RATE_INTEREST_PRIMARY",
            "mean",
        ),
        # Approved application amounts
        "PREV_APPROVED_CREDIT_MEAN": (
            "APPROVED_CREDIT_AMOUNT",
            "mean",
        ),
        "PREV_APPROVED_CREDIT_MAX": (
            "APPROVED_CREDIT_AMOUNT",
            "max",
        ),
        "PREV_APPROVED_APPLICATION_MEAN": (
            "APPROVED_APPLICATION_AMOUNT",
            "mean",
        ),
        "PREV_APPROVED_ANNUITY_MEAN": (
            "APPROVED_ANNUITY_AMOUNT",
            "mean",
        ),
        # Payment and rejection history
        "PREV_PAYMENT_OK_COUNT": (
            "IS_PAYMENT_OK",
            "sum",
        ),
        "PREV_REFUSED_REASON_COUNT": (
            "IS_REFUSED_REASON",
            "sum",
        ),
        # Missing-value indicators
        "PREV_MISSING_CREDIT_COUNT": (
            "AMT_CREDIT",
            lambda x: x.isna().sum(),
        ),
        "PREV_MISSING_ANNUITY_COUNT": (
            "AMT_ANNUITY",
            lambda x: x.isna().sum(),
        ),
    }

    prev_agg = grouped.agg(**aggregation).reset_index()

    # -----------------------------------------------------
    # 3. Derived customer-level features
    # -----------------------------------------------------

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

    prev_agg["PREV_UNUSED_RATE"] = _safe_ratio(
        prev_agg["PREV_UNUSED_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_PAYMENT_OK_RATE"] = _safe_ratio(
        prev_agg["PREV_PAYMENT_OK_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_REFUSED_REASON_RATE"] = _safe_ratio(
        prev_agg["PREV_REFUSED_REASON_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_CREDIT_APPLICATION_RATIO"] = _safe_ratio(
        prev_agg["PREV_AMT_CREDIT_SUM"],
        prev_agg["PREV_AMT_APPLICATION_SUM"],
    )

    prev_agg["PREV_APPROVED_CREDIT_SHARE"] = _safe_ratio(
        prev_agg["PREV_APPROVED_CREDIT_MEAN"],
        prev_agg["PREV_AMT_CREDIT_MEAN"],
    )

    prev_agg["PREV_MISSING_CREDIT_RATE"] = _safe_ratio(
        prev_agg["PREV_MISSING_CREDIT_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    prev_agg["PREV_MISSING_ANNUITY_RATE"] = _safe_ratio(
        prev_agg["PREV_MISSING_ANNUITY_COUNT"],
        prev_agg["PREV_APP_COUNT"],
    )

    # -----------------------------------------------------
    # 4. Final validation
    # -----------------------------------------------------

    if prev_agg["SK_ID_CURR"].duplicated().any():
        raise RuntimeError("Duplicate SK_ID_CURR values found after aggregation.")

    feature_columns = [column for column in prev_agg.columns if column != "SK_ID_CURR"]

    prev_agg[feature_columns] = prev_agg[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    logger.info(
        "Previous application feature engineering completed. " "Output shape: %s",
        prev_agg.shape,
    )

    return prev_agg
