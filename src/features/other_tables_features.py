"""
Feature engineering for POS_CASH, installments_payments,
and credit_card_balance tables.

Creates customer-level aggregated features.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


POS_REQUIRED_COLUMNS = {
    "SK_ID_CURR",
    "SK_ID_PREV",
    "SK_DPD",
    "SK_DPD_DEF",
    "NAME_CONTRACT_STATUS",
    "MONTHS_BALANCE",
    "CNT_INSTALMENT",
    "CNT_INSTALMENT_FUTURE",
}

INSTALLMENTS_REQUIRED_COLUMNS = {
    "SK_ID_CURR",
    "SK_ID_PREV",
    "AMT_PAYMENT",
    "AMT_INSTALMENT",
    "DAYS_ENTRY_PAYMENT",
    "DAYS_INSTALMENT",
}

CC_REQUIRED_COLUMNS = {
    "SK_ID_CURR",
    "SK_ID_PREV",
    "SK_DPD",
    "SK_DPD_DEF",
    "NAME_CONTRACT_STATUS",
    "AMT_BALANCE",
    "AMT_CREDIT_LIMIT_ACTUAL",
    "AMT_PAYMENT_CURRENT",
    "AMT_INST_MIN_REGULARITY",
    "AMT_DRAWINGS_CURRENT",
    "MONTHS_BALANCE",
}


def _validate_input(
    df: pd.DataFrame,
    required_columns: set[str],
    table_name: str,
) -> None:
    """Validate input DataFrame and required columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{table_name} must be a pandas DataFrame.")

    if df.empty:
        raise ValueError(f"{table_name} DataFrame is empty.")

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{table_name} is missing required columns: " f"{sorted(missing_columns)}"
        )

    if df["SK_ID_CURR"].isna().any():
        raise ValueError(f"{table_name} contains missing SK_ID_CURR values.")

    if df["SK_ID_PREV"].isna().any():
        raise ValueError(f"{table_name} contains missing SK_ID_PREV values.")


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate ratios safely, preserving undefined values as NaN."""

    numerator = pd.to_numeric(numerator, errors="coerce")
    denominator = pd.to_numeric(denominator, errors="coerce")

    result = numerator / denominator.replace(0, np.nan)

    return result.replace([np.inf, -np.inf], np.nan)


def _convert_numeric(
    df: pd.DataFrame,
    columns: list[str],
) -> None:
    """Convert selected columns to numeric values."""

    for column in columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )


def _finalize_features(
    df: pd.DataFrame,
    table_name: str,
) -> pd.DataFrame:
    """Validate and clean customer-level features."""

    if df["SK_ID_CURR"].duplicated().any():
        raise RuntimeError(f"{table_name} contains duplicate SK_ID_CURR values.")

    feature_columns = [column for column in df.columns if column != "SK_ID_CURR"]

    df[feature_columns] = df[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    return df


# ============================================================
# 1. POS CASH FEATURES
# ============================================================


def create_pos_cash_features(
    pos: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level features from POS_CASH_balance.
    """

    _validate_input(
        pos,
        POS_REQUIRED_COLUMNS,
        "POS_CASH_balance",
    )

    pos = pos.copy()

    logger.info("POS_CASH raw shape: %s", pos.shape)

    numeric_columns = [
        "SK_DPD",
        "SK_DPD_DEF",
        "MONTHS_BALANCE",
        "CNT_INSTALMENT",
        "CNT_INSTALMENT_FUTURE",
    ]

    _convert_numeric(pos, numeric_columns)

    # --------------------------------------------------
    # Delinquency features
    # --------------------------------------------------

    pos["IS_DPD"] = pos["SK_DPD"].gt(0).astype("int8")

    pos["IS_SEVERE_DPD"] = pos["SK_DPD"].gt(30).astype("int8")

    pos["IS_DPD_OBSERVED"] = pos["SK_DPD"].notna().astype("int8")

    # --------------------------------------------------
    # Contract status
    # --------------------------------------------------

    status = pos["NAME_CONTRACT_STATUS"]

    pos["IS_COMPLETED"] = status.eq("Completed").astype("int8")

    pos["IS_ACTIVE"] = status.eq("Active").astype("int8")

    pos["IS_SIGNED"] = status.eq("Signed").astype("int8")

    # --------------------------------------------------
    # Installment progress
    # --------------------------------------------------

    pos["INSTALMENT_COMPLETED"] = pos["CNT_INSTALMENT"] - pos["CNT_INSTALMENT_FUTURE"]

    pos["INSTALMENT_COMPLETION_RATIO"] = _safe_ratio(
        pos["INSTALMENT_COMPLETED"],
        pos["CNT_INSTALMENT"],
    )

    # --------------------------------------------------
    # Customer-level aggregation
    # --------------------------------------------------

    pos_agg = (
        pos.groupby("SK_ID_CURR", observed=True)
        .agg(
            POS_COUNT=("SK_ID_PREV", "count"),
            POS_DPD_COUNT=("IS_DPD", "sum"),
            POS_SEVERE_DPD_COUNT=("IS_SEVERE_DPD", "sum"),
            POS_DPD_OBSERVED_COUNT=("IS_DPD_OBSERVED", "sum"),
            POS_COMPLETED_COUNT=("IS_COMPLETED", "sum"),
            POS_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
            POS_SIGNED_COUNT=("IS_SIGNED", "sum"),
            POS_DPD_MEAN=("SK_DPD", "mean"),
            POS_DPD_MAX=("SK_DPD", "max"),
            POS_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
            POS_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
            POS_MONTHS_MEAN=("MONTHS_BALANCE", "mean"),
            POS_MONTHS_MIN=("MONTHS_BALANCE", "min"),
            POS_CNT_INSTALMENT_MEAN=("CNT_INSTALMENT", "mean"),
            POS_CNT_INSTALMENT_FUTURE_MEAN=(
                "CNT_INSTALMENT_FUTURE",
                "mean",
            ),
            POS_INSTALMENT_COMPLETION_MEAN=(
                "INSTALMENT_COMPLETION_RATIO",
                "mean",
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Derived features
    # --------------------------------------------------

    pos_agg["POS_DPD_RATIO"] = _safe_ratio(
        pos_agg["POS_DPD_COUNT"],
        pos_agg["POS_DPD_OBSERVED_COUNT"],
    )

    pos_agg["POS_SEVERE_DPD_RATIO"] = _safe_ratio(
        pos_agg["POS_SEVERE_DPD_COUNT"],
        pos_agg["POS_DPD_OBSERVED_COUNT"],
    )

    pos_agg["POS_COMPLETED_RATIO"] = _safe_ratio(
        pos_agg["POS_COMPLETED_COUNT"],
        pos_agg["POS_COUNT"],
    )

    pos_agg["POS_ACTIVE_RATIO"] = _safe_ratio(
        pos_agg["POS_ACTIVE_COUNT"],
        pos_agg["POS_COUNT"],
    )

    pos_agg = _finalize_features(
        pos_agg,
        "POS_CASH features",
    )

    logger.info("POS_CASH features shape: %s", pos_agg.shape)

    return pos_agg


# ============================================================
# 2. INSTALLMENT FEATURES
# ============================================================


def create_installments_features(
    inst: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level features from installments_payments.
    """

    _validate_input(
        inst,
        INSTALLMENTS_REQUIRED_COLUMNS,
        "installments_payments",
    )

    inst = inst.copy()

    logger.info("Installments raw shape: %s", inst.shape)

    # --------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------

    numeric_columns = [
        "AMT_PAYMENT",
        "AMT_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "DAYS_INSTALMENT",
    ]

    _convert_numeric(inst, numeric_columns)

    # --------------------------------------------------
    # Payment differences and ratios
    # --------------------------------------------------

    inst["PAYMENT_DIFF"] = inst["AMT_PAYMENT"] - inst["AMT_INSTALMENT"]

    inst["PAYMENT_RATIO"] = _safe_ratio(
        inst["AMT_PAYMENT"],
        inst["AMT_INSTALMENT"],
    )

    # Positive difference means payment was late.
    inst["DAYS_DIFF"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]

    # --------------------------------------------------
    # Payment behaviour indicators
    # --------------------------------------------------

    inst["IS_LATE"] = inst["DAYS_DIFF"].gt(0).astype("int8")

    inst["IS_SEVERE_LATE"] = inst["DAYS_DIFF"].gt(30).astype("int8")

    inst["IS_EARLY"] = inst["DAYS_DIFF"].lt(0).astype("int8")

    inst["IS_UNDERPAID"] = inst["PAYMENT_DIFF"].lt(0).astype("int8")

    inst["IS_OVERPAID"] = inst["PAYMENT_DIFF"].gt(0).astype("int8")

    inst["IS_PAYMENT_OBSERVED"] = inst["DAYS_DIFF"].notna().astype("int8")

    inst["IS_AMOUNT_OBSERVED"] = inst["PAYMENT_DIFF"].notna().astype("int8")

    # --------------------------------------------------
    # Customer-level aggregation
    # --------------------------------------------------

    inst_agg = (
        inst.groupby("SK_ID_CURR", observed=True)
        .agg(
            INST_COUNT=("SK_ID_PREV", "count"),
            INST_LATE_COUNT=("IS_LATE", "sum"),
            INST_SEVERE_LATE_COUNT=("IS_SEVERE_LATE", "sum"),
            INST_EARLY_COUNT=("IS_EARLY", "sum"),
            INST_UNDERPAID_COUNT=("IS_UNDERPAID", "sum"),
            INST_OVERPAID_COUNT=("IS_OVERPAID", "sum"),
            INST_PAYMENT_OBSERVED_COUNT=(
                "IS_PAYMENT_OBSERVED",
                "sum",
            ),
            INST_AMOUNT_OBSERVED_COUNT=(
                "IS_AMOUNT_OBSERVED",
                "sum",
            ),
            INST_PAYMENT_DIFF_MEAN=("PAYMENT_DIFF", "mean"),
            INST_PAYMENT_DIFF_MAX=("PAYMENT_DIFF", "max"),
            INST_PAYMENT_DIFF_MIN=("PAYMENT_DIFF", "min"),
            INST_PAYMENT_DIFF_SUM=("PAYMENT_DIFF", "sum"),
            INST_PAYMENT_RATIO_MEAN=("PAYMENT_RATIO", "mean"),
            INST_DAYS_DIFF_MEAN=("DAYS_DIFF", "mean"),
            INST_DAYS_DIFF_MAX=("DAYS_DIFF", "max"),
            INST_DAYS_DIFF_MIN=("DAYS_DIFF", "min"),
            INST_AMT_INSTALMENT_MEAN=("AMT_INSTALMENT", "mean"),
            INST_AMT_INSTALMENT_SUM=("AMT_INSTALMENT", "sum"),
            INST_AMT_PAYMENT_MEAN=("AMT_PAYMENT", "mean"),
            INST_AMT_PAYMENT_SUM=("AMT_PAYMENT", "sum"),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Derived features
    # --------------------------------------------------

    # Use observed payment records as the denominator.
    # Missing payment dates should not automatically count as
    # successful on-time payments.

    inst_agg["INST_LATE_RATIO"] = _safe_ratio(
        inst_agg["INST_LATE_COUNT"],
        inst_agg["INST_PAYMENT_OBSERVED_COUNT"],
    )

    inst_agg["INST_SEVERE_LATE_RATIO"] = _safe_ratio(
        inst_agg["INST_SEVERE_LATE_COUNT"],
        inst_agg["INST_PAYMENT_OBSERVED_COUNT"],
    )

    inst_agg["INST_EARLY_RATIO"] = _safe_ratio(
        inst_agg["INST_EARLY_COUNT"],
        inst_agg["INST_PAYMENT_OBSERVED_COUNT"],
    )

    inst_agg["INST_UNDERPAID_RATIO"] = _safe_ratio(
        inst_agg["INST_UNDERPAID_COUNT"],
        inst_agg["INST_AMOUNT_OBSERVED_COUNT"],
    )

    inst_agg["INST_OVERPAID_RATIO"] = _safe_ratio(
        inst_agg["INST_OVERPAID_COUNT"],
        inst_agg["INST_AMOUNT_OBSERVED_COUNT"],
    )

    inst_agg["INST_PAYMENT_TOTAL_RATIO"] = _safe_ratio(
        inst_agg["INST_AMT_PAYMENT_SUM"],
        inst_agg["INST_AMT_INSTALMENT_SUM"],
    )

    inst_agg = _finalize_features(
        inst_agg,
        "Installments features",
    )

    logger.info("Installments features shape: %s", inst_agg.shape)

    return inst_agg


# ============================================================
# 3. CREDIT CARD FEATURES
# ============================================================


def create_credit_card_features(
    cc: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level features from credit_card_balance.
    """

    _validate_input(
        cc,
        CC_REQUIRED_COLUMNS,
        "credit_card_balance",
    )

    cc = cc.copy()

    logger.info("Credit card raw shape: %s", cc.shape)

    # --------------------------------------------------
    # Numeric conversion
    # --------------------------------------------------

    numeric_columns = [
        "SK_DPD",
        "SK_DPD_DEF",
        "AMT_BALANCE",
        "AMT_CREDIT_LIMIT_ACTUAL",
        "AMT_PAYMENT_CURRENT",
        "AMT_INST_MIN_REGULARITY",
        "AMT_DRAWINGS_CURRENT",
        "MONTHS_BALANCE",
    ]

    _convert_numeric(cc, numeric_columns)

    # --------------------------------------------------
    # Delinquency indicators
    # --------------------------------------------------

    cc["IS_DPD"] = cc["SK_DPD"].gt(0).astype("int8")

    cc["IS_SEVERE_DPD"] = cc["SK_DPD"].gt(30).astype("int8")

    cc["IS_DPD_OBSERVED"] = cc["SK_DPD"].notna().astype("int8")

    cc["IS_ACTIVE"] = cc["NAME_CONTRACT_STATUS"].eq("Active").astype("int8")

    # --------------------------------------------------
    # Credit utilization and payment ratios
    # --------------------------------------------------

    cc["UTILIZATION_RATIO"] = _safe_ratio(
        cc["AMT_BALANCE"],
        cc["AMT_CREDIT_LIMIT_ACTUAL"],
    )

    cc["PAYMENT_MIN_RATIO"] = _safe_ratio(
        cc["AMT_PAYMENT_CURRENT"],
        cc["AMT_INST_MIN_REGULARITY"],
    )

    # --------------------------------------------------
    # Customer-level aggregation
    # --------------------------------------------------

    cc_agg = (
        cc.groupby("SK_ID_CURR", observed=True)
        .agg(
            CC_COUNT=("SK_ID_PREV", "count"),
            CC_DPD_COUNT=("IS_DPD", "sum"),
            CC_SEVERE_DPD_COUNT=("IS_SEVERE_DPD", "sum"),
            CC_DPD_OBSERVED_COUNT=("IS_DPD_OBSERVED", "sum"),
            CC_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
            CC_DPD_MEAN=("SK_DPD", "mean"),
            CC_DPD_MAX=("SK_DPD", "max"),
            CC_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
            CC_BALANCE_MEAN=("AMT_BALANCE", "mean"),
            CC_BALANCE_MAX=("AMT_BALANCE", "max"),
            CC_BALANCE_SUM=("AMT_BALANCE", "sum"),
            CC_LIMIT_MEAN=("AMT_CREDIT_LIMIT_ACTUAL", "mean"),
            CC_LIMIT_MAX=("AMT_CREDIT_LIMIT_ACTUAL", "max"),
            CC_UTILIZATION_MEAN=("UTILIZATION_RATIO", "mean"),
            CC_UTILIZATION_MAX=("UTILIZATION_RATIO", "max"),
            CC_DRAWINGS_MEAN=("AMT_DRAWINGS_CURRENT", "mean"),
            CC_DRAWINGS_SUM=("AMT_DRAWINGS_CURRENT", "sum"),
            CC_PAYMENT_MEAN=("AMT_PAYMENT_CURRENT", "mean"),
            CC_PAYMENT_SUM=("AMT_PAYMENT_CURRENT", "sum"),
            CC_MIN_PAYMENT_MEAN=("AMT_INST_MIN_REGULARITY", "mean"),
            CC_PAYMENT_MIN_RATIO_MEAN=(
                "PAYMENT_MIN_RATIO",
                "mean",
            ),
            CC_MONTHS_MEAN=("MONTHS_BALANCE", "mean"),
            CC_MONTHS_MIN=("MONTHS_BALANCE", "min"),
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Derived features
    # --------------------------------------------------

    cc_agg["CC_DPD_RATIO"] = _safe_ratio(
        cc_agg["CC_DPD_COUNT"],
        cc_agg["CC_DPD_OBSERVED_COUNT"],
    )

    cc_agg["CC_SEVERE_DPD_RATIO"] = _safe_ratio(
        cc_agg["CC_SEVERE_DPD_COUNT"],
        cc_agg["CC_DPD_OBSERVED_COUNT"],
    )

    # Average monthly utilization is more meaningful than
    # dividing cumulative balances by maximum credit limit.

    cc_agg["CC_UTILIZATION_AVG"] = cc_agg["CC_UTILIZATION_MEAN"]

    cc_agg["CC_PAYMENT_BALANCE_RATIO"] = _safe_ratio(
        cc_agg["CC_PAYMENT_SUM"],
        cc_agg["CC_BALANCE_SUM"],
    )

    cc_agg["CC_ACTIVE_RATIO"] = _safe_ratio(
        cc_agg["CC_ACTIVE_COUNT"],
        cc_agg["CC_COUNT"],
    )

    cc_agg = _finalize_features(
        cc_agg,
        "Credit card features",
    )

    logger.info("Credit card features shape: %s", cc_agg.shape)

    return cc_agg


# ============================================================
# 4. MASTER FUNCTION
# ============================================================


def create_other_tables_features(
    pos: pd.DataFrame,
    inst: pd.DataFrame,
    cc: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create and merge customer-level features from:

    - POS_CASH_balance
    - installments_payments
    - credit_card_balance

    Returns
    -------
    pd.DataFrame
        Combined customer-level feature DataFrame.
    """

    logger.info("Processing POS_CASH features.")

    pos_agg = create_pos_cash_features(pos)

    logger.info("Processing installment features.")

    inst_agg = create_installments_features(inst)

    logger.info("Processing credit card features.")

    cc_agg = create_credit_card_features(cc)

    # --------------------------------------------------
    # Merge customer-level feature tables
    # --------------------------------------------------

    logger.info("Merging all three feature tables.")

    merged = pos_agg.merge(
        inst_agg,
        on="SK_ID_CURR",
        how="outer",
        validate="one_to_one",
    )

    merged = merged.merge(
        cc_agg,
        on="SK_ID_CURR",
        how="outer",
        validate="one_to_one",
    )

    merged = _finalize_features(
        merged,
        "Combined other tables features",
    )

    logger.info(
        "Final other tables feature shape: %s",
        merged.shape,
    )

    return merged
