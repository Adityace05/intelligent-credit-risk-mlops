"""
Feature engineering for POS_CASH, installments_payments,
and credit_card_balance tables.

Creates customer-level aggregated features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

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

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{table_name} is missing required columns: " f"{sorted(missing_columns)}"
        )

    if df["SK_ID_CURR"].isna().any():
        raise ValueError(f"{table_name} contains missing SK_ID_CURR values.")


def _safe_ratio(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """Calculate a ratio safely without infinite values."""

    numerator = pd.to_numeric(
        numerator,
        errors="coerce",
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce",
    )

    result = numerator / denominator.replace(0, np.nan)

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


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
    """Perform final checks on customer-level features."""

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

    Parameters
    ----------
    pos:
        Raw POS_CASH_balance DataFrame.

    Returns
    -------
    pd.DataFrame
        Customer-level POS features.
    """

    _validate_input(
        pos,
        POS_REQUIRED_COLUMNS,
        "POS_CASH_balance",
    )

    pos = pos.copy()

    print(f"   POS_CASH raw: {pos.shape}")

    # Numeric conversion.
    numeric_columns = [
        "SK_DPD",
        "SK_DPD_DEF",
        "MONTHS_BALANCE",
        "CNT_INSTALMENT",
        "CNT_INSTALMENT_FUTURE",
    ]

    _convert_numeric(pos, numeric_columns)

    # --------------------------------------------------
    # Delinquency flags
    # --------------------------------------------------

    pos["IS_DPD"] = (pos["SK_DPD"] > 0).astype("int8")

    pos["IS_SEVERE_DPD"] = (pos["SK_DPD"] > 30).astype("int8")

    # --------------------------------------------------
    # Contract status flags
    # --------------------------------------------------

    pos["IS_COMPLETED"] = (pos["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")

    pos["IS_ACTIVE"] = (pos["NAME_CONTRACT_STATUS"] == "Active").astype("int8")

    # --------------------------------------------------
    # Customer-level aggregation
    # --------------------------------------------------

    pos_agg = (
        pos.groupby("SK_ID_CURR")
        .agg(
            POS_COUNT=("SK_ID_PREV", "count"),
            POS_DPD_COUNT=("IS_DPD", "sum"),
            POS_SEVERE_DPD_COUNT=("IS_SEVERE_DPD", "sum"),
            POS_COMPLETED_COUNT=("IS_COMPLETED", "sum"),
            POS_ACTIVE_COUNT=("IS_ACTIVE", "sum"),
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
        )
        .reset_index()
    )

    # --------------------------------------------------
    # Derived features
    # --------------------------------------------------

    pos_agg["POS_DPD_RATIO"] = _safe_ratio(
        pos_agg["POS_DPD_COUNT"],
        pos_agg["POS_COUNT"],
    )

    pos_agg["POS_SEVERE_DPD_RATIO"] = _safe_ratio(
        pos_agg["POS_SEVERE_DPD_COUNT"],
        pos_agg["POS_COUNT"],
    )

    pos_agg["POS_COMPLETED_RATIO"] = _safe_ratio(
        pos_agg["POS_COMPLETED_COUNT"],
        pos_agg["POS_COUNT"],
    )

    pos_agg = _finalize_features(
        pos_agg,
        "POS_CASH features",
    )

    print(f"   POS_CASH features: {pos_agg.shape}")

    return pos_agg


# ============================================================
# 2. INSTALLMENTS FEATURES
# ============================================================


def create_installments_features(
    inst: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level features from installments_payments.

    Parameters
    ----------
    inst:
        Raw installments_payments DataFrame.

    Returns
    -------
    pd.DataFrame
        Customer-level installment features.
    """

    _validate_input(
        inst,
        INSTALLMENTS_REQUIRED_COLUMNS,
        "installments_payments",
    )

    inst = inst.copy()

    print(f"   Installments raw: {inst.shape}")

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
    # Payment differences
    # --------------------------------------------------

    inst["PAYMENT_DIFF"] = inst["AMT_PAYMENT"] - inst["AMT_INSTALMENT"]

    inst["PAYMENT_RATIO"] = _safe_ratio(
        inst["AMT_PAYMENT"],
        inst["AMT_INSTALMENT"],
    )

    # Positive DAYS_DIFF means payment was late.
    inst["DAYS_DIFF"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]

    # --------------------------------------------------
    # Payment behaviour flags
    # --------------------------------------------------

    inst["IS_LATE"] = (inst["DAYS_DIFF"] > 0).astype("int8")

    inst["IS_SEVERE_LATE"] = (inst["DAYS_DIFF"] > 30).astype("int8")

    inst["IS_EARLY"] = (inst["DAYS_DIFF"] < 0).astype("int8")

    inst["IS_UNDERPAID"] = (inst["PAYMENT_DIFF"] < 0).astype("int8")

    inst["IS_OVERPAID"] = (inst["PAYMENT_DIFF"] > 0).astype("int8")

    # --------------------------------------------------
    # Customer-level aggregation
    # --------------------------------------------------

    inst_agg = (
        inst.groupby("SK_ID_CURR")
        .agg(
            INST_COUNT=("SK_ID_PREV", "count"),
            INST_LATE_COUNT=("IS_LATE", "sum"),
            INST_SEVERE_LATE_COUNT=("IS_SEVERE_LATE", "sum"),
            INST_EARLY_COUNT=("IS_EARLY", "sum"),
            INST_UNDERPAID_COUNT=("IS_UNDERPAID", "sum"),
            INST_OVERPAID_COUNT=("IS_OVERPAID", "sum"),
            INST_PAYMENT_DIFF_MEAN=("PAYMENT_DIFF", "mean"),
            INST_PAYMENT_DIFF_MAX=("PAYMENT_DIFF", "max"),
            INST_PAYMENT_DIFF_MIN=("PAYMENT_DIFF", "min"),
            INST_PAYMENT_DIFF_SUM=("PAYMENT_DIFF", "sum"),
            INST_PAYMENT_RATIO_MEAN=("PAYMENT_RATIO", "mean"),
            INST_DAYS_DIFF_MEAN=("DAYS_DIFF", "mean"),
            INST_DAYS_DIFF_MAX=("DAYS_DIFF", "max"),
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

    inst_agg["INST_LATE_RATIO"] = _safe_ratio(
        inst_agg["INST_LATE_COUNT"],
        inst_agg["INST_COUNT"],
    )

    inst_agg["INST_SEVERE_LATE_RATIO"] = _safe_ratio(
        inst_agg["INST_SEVERE_LATE_COUNT"],
        inst_agg["INST_COUNT"],
    )

    inst_agg["INST_UNDERPAID_RATIO"] = _safe_ratio(
        inst_agg["INST_UNDERPAID_COUNT"],
        inst_agg["INST_COUNT"],
    )

    inst_agg["INST_PAYMENT_TOTAL_RATIO"] = _safe_ratio(
        inst_agg["INST_AMT_PAYMENT_SUM"],
        inst_agg["INST_AMT_INSTALMENT_SUM"],
    )

    inst_agg = _finalize_features(
        inst_agg,
        "Installments features",
    )

    print(f"   Installments features: {inst_agg.shape}")

    return inst_agg


# ============================================================
# 3. CREDIT CARD FEATURES
# ============================================================


def create_credit_card_features(
    cc: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create customer-level features from credit_card_balance.

    Parameters
    ----------
    cc:
        Raw credit_card_balance DataFrame.

    Returns
    -------
    pd.DataFrame
        Customer-level credit card features.
    """

    _validate_input(
        cc,
        CC_REQUIRED_COLUMNS,
        "credit_card_balance",
    )

    cc = cc.copy()

    print(f"   Credit card raw: {cc.shape}")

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
    # Delinquency flags
    # --------------------------------------------------

    cc["IS_DPD"] = (cc["SK_DPD"] > 0).astype("int8")

    cc["IS_SEVERE_DPD"] = (cc["SK_DPD"] > 30).astype("int8")

    cc["IS_ACTIVE"] = (cc["NAME_CONTRACT_STATUS"] == "Active").astype("int8")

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
        cc.groupby("SK_ID_CURR")
        .agg(
            CC_COUNT=("SK_ID_PREV", "count"),
            CC_DPD_COUNT=("IS_DPD", "sum"),
            CC_SEVERE_DPD_COUNT=("IS_SEVERE_DPD", "sum"),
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
            CC_PAYMENT_MIN_RATIO_MEAN=("PAYMENT_MIN_RATIO", "mean"),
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
        cc_agg["CC_COUNT"],
    )

    cc_agg["CC_SEVERE_DPD_RATIO"] = _safe_ratio(
        cc_agg["CC_SEVERE_DPD_COUNT"],
        cc_agg["CC_COUNT"],
    )

    cc_agg["CC_UTILIZATION_AVG"] = _safe_ratio(
        cc_agg["CC_BALANCE_SUM"],
        cc_agg["CC_LIMIT_MAX"],
    )

    cc_agg["CC_PAYMENT_BALANCE_RATIO"] = _safe_ratio(
        cc_agg["CC_PAYMENT_SUM"],
        cc_agg["CC_BALANCE_SUM"],
    )

    cc_agg = _finalize_features(
        cc_agg,
        "Credit card features",
    )

    print(f"   Credit card features: {cc_agg.shape}")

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

    print("   Processing POS_CASH...")

    pos_agg = create_pos_cash_features(pos)

    print("   Processing Installments...")

    inst_agg = create_installments_features(inst)

    print("   Processing Credit Card...")

    cc_agg = create_credit_card_features(cc)

    # --------------------------------------------------
    # Merge all customer-level feature tables
    # --------------------------------------------------

    print("   Merging all 3 tables...")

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

    print(f"   Final other_tables features: {merged.shape}")

    return merged
