"""Feature engineering for POS_CASH, installments, credit_card tables"""
import pandas as pd
import numpy as np


def create_pos_cash_features(pos: pd.DataFrame) -> pd.DataFrame:
    """
    Create customer-level features from POS_CASH_balance.
    ~10M rows → customer aggregation.
    """
    print(f"   POS_CASH raw: {pos.shape}")
    pos = pos.copy()
    
    # Status flags
    pos["IS_DPD"] = (pos["SK_DPD"] > 0).astype("int8")
    pos["IS_SEVERE_DPD"] = (pos["SK_DPD"] > 30).astype("int8")
    pos["IS_COMPLETED"] = (pos["NAME_CONTRACT_STATUS"] == "Completed").astype("int8")
    pos["IS_ACTIVE"] = (pos["NAME_CONTRACT_STATUS"] == "Active").astype("int8")
    
    # Aggregate to customer
    pos_agg = pos.groupby("SK_ID_CURR").agg(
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
        POS_CNT_INSTALMENT_FUTURE_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
    ).reset_index()
    
    # Derived
    pos_agg["POS_DPD_RATIO"] = pos_agg["POS_DPD_COUNT"] / (pos_agg["POS_COUNT"] + 1)
    pos_agg["POS_SEVERE_DPD_RATIO"] = (
        pos_agg["POS_SEVERE_DPD_COUNT"] / (pos_agg["POS_COUNT"] + 1)
    )
    pos_agg["POS_COMPLETED_RATIO"] = (
        pos_agg["POS_COMPLETED_COUNT"] / (pos_agg["POS_COUNT"] + 1)
    )
    
    print(f"   POS_CASH features: {pos_agg.shape}")
    return pos_agg


def create_installments_features(inst: pd.DataFrame) -> pd.DataFrame:
    """
    Create customer-level features from installments_payments.
    ~13M rows → customer aggregation.
    """
    print(f"   Installments raw: {inst.shape}")
    inst = inst.copy()
    
    # Payment difference (actual vs scheduled)
    inst["PAYMENT_DIFF"] = inst["AMT_PAYMENT"] - inst["AMT_INSTALMENT"]
    inst["PAYMENT_RATIO"] = inst["AMT_PAYMENT"] / (inst["AMT_INSTALMENT"] + 1)
    
    # Days difference
    inst["DAYS_DIFF"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["IS_LATE"] = (inst["DAYS_DIFF"] > 0).astype("int8")
    inst["IS_SEVERE_LATE"] = (inst["DAYS_DIFF"] > 30).astype("int8")
    inst["IS_EARLY"] = (inst["DAYS_DIFF"] < 0).astype("int8")
    
    # Underpayment
    inst["IS_UNDERPAID"] = (inst["PAYMENT_DIFF"] < 0).astype("int8")
    inst["IS_OVERPAID"] = (inst["PAYMENT_DIFF"] > 0).astype("int8")
    
    # Aggregate
    inst_agg = inst.groupby("SK_ID_CURR").agg(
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
    ).reset_index()
    
    # Derived
    inst_agg["INST_LATE_RATIO"] = inst_agg["INST_LATE_COUNT"] / (inst_agg["INST_COUNT"] + 1)
    inst_agg["INST_SEVERE_LATE_RATIO"] = (
        inst_agg["INST_SEVERE_LATE_COUNT"] / (inst_agg["INST_COUNT"] + 1)
    )
    inst_agg["INST_UNDERPAID_RATIO"] = (
        inst_agg["INST_UNDERPAID_COUNT"] / (inst_agg["INST_COUNT"] + 1)
    )
    inst_agg["INST_PAYMENT_TOTAL_RATIO"] = (
        inst_agg["INST_AMT_PAYMENT_SUM"] / (inst_agg["INST_AMT_INSTALMENT_SUM"] + 1)
    )
    
    print(f"   Installments features: {inst_agg.shape}")
    return inst_agg


def create_credit_card_features(cc: pd.DataFrame) -> pd.DataFrame:
    """
    Create customer-level features from credit_card_balance.
    ~3.8M rows → customer aggregation.
    """
    print(f"   Credit card raw: {cc.shape}")
    cc = cc.copy()
    
    # Status flags
    cc["IS_DPD"] = (cc["SK_DPD"] > 0).astype("int8")
    cc["IS_SEVERE_DPD"] = (cc["SK_DPD"] > 30).astype("int8")
    cc["IS_ACTIVE"] = (cc["NAME_CONTRACT_STATUS"] == "Active").astype("int8")
    
    # Utilization ratio (how much of limit used)
    cc["UTILIZATION_RATIO"] = cc["AMT_BALANCE"] / (cc["AMT_CREDIT_LIMIT_ACTUAL"] + 1)
    cc["PAYMENT_MIN_RATIO"] = (
        cc["AMT_PAYMENT_CURRENT"] / (cc["AMT_INST_MIN_REGULARITY"] + 1)
    )
    
    # Aggregate
    cc_agg = cc.groupby("SK_ID_CURR").agg(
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
    ).reset_index()
    
    # Derived
    cc_agg["CC_DPD_RATIO"] = cc_agg["CC_DPD_COUNT"] / (cc_agg["CC_COUNT"] + 1)
    cc_agg["CC_SEVERE_DPD_RATIO"] = (
        cc_agg["CC_SEVERE_DPD_COUNT"] / (cc_agg["CC_COUNT"] + 1)
    )
    cc_agg["CC_UTILIZATION_AVG"] = (
        cc_agg["CC_BALANCE_SUM"] / (cc_agg["CC_LIMIT_MAX"] + 1)
    )
    cc_agg["CC_PAYMENT_BALANCE_RATIO"] = (
        cc_agg["CC_PAYMENT_SUM"] / (cc_agg["CC_BALANCE_SUM"] + 1)
    )
    
    print(f"   Credit card features: {cc_agg.shape}")
    return cc_agg


def create_other_tables_features(pos: pd.DataFrame,
                                   inst: pd.DataFrame,
                                   cc: pd.DataFrame) -> pd.DataFrame:
    """
    Master function: create all features from POS_CASH, installments, credit_card.
    Each returns customer-level aggregation, then all merged.
    """
    print("   Processing POS_CASH...")
    pos_agg = create_pos_cash_features(pos)
    
    print("   Processing Installments...")
    inst_agg = create_installments_features(inst)
    
    print("   Processing Credit Card...")
    cc_agg = create_credit_card_features(cc)
    
    # Merge all on SK_ID_CURR
    print("   Merging all 3 tables...")
    merged = pos_agg.merge(inst_agg, on="SK_ID_CURR", how="outer")
    merged = merged.merge(cc_agg, on="SK_ID_CURR", how="outer")
    
    print(f"   Final other_tables features: {merged.shape}")
    return merged