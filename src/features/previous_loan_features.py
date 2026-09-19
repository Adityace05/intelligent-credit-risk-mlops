"""Feature engineering for previous_application table"""
import pandas as pd
import numpy as np


def create_previous_loan_features(prev: pd.DataFrame) -> pd.DataFrame:
    """
    Create customer-level previous_application features.
    
    Args:
        prev: Raw previous_application.csv (~1.6M rows)
    
    Returns:
        DataFrame with SK_ID_CURR + aggregated features
    """
    print(f"   Previous applications raw: {prev.shape}")
    
    prev = prev.copy()
    
    # ─── Numeric ratios ───
    prev["APPLICATION_CREDIT_RATIO"] = (
        prev["AMT_APPLICATION"] / (prev["AMT_CREDIT"] + 1)
    )
    prev["CREDIT_GOODS_RATIO"] = (
        prev["AMT_CREDIT"] / (prev["AMT_GOODS_PRICE"] + 1)
    )
    prev["DOWN_PAYMENT_RATIO"] = (
        prev["AMT_DOWN_PAYMENT"] / (prev["AMT_CREDIT"] + 1)
    )
    prev["CREDIT_ANNUITY_RATIO"] = (
        prev["AMT_CREDIT"] / (prev["AMT_ANNUITY"] + 1)
    )
    
    # ─── Status flags ───
    prev["STATUS_APPROVED"] = (prev["NAME_CONTRACT_STATUS"] == "Approved").astype("int8")
    prev["STATUS_REFUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Refused").astype("int8")
    prev["STATUS_CANCELED"] = (prev["NAME_CONTRACT_STATUS"] == "Canceled").astype("int8")
    prev["STATUS_UNUSED"] = (prev["NAME_CONTRACT_STATUS"] == "Unused offer").astype("int8")
    
    # ─── Application type flags ───
    prev["IS_CONSUMER_LOANS"] = (prev["NAME_CONTRACT_TYPE"] == "Consumer loans").astype("int8")
    prev["IS_CASH_LOANS"] = (prev["NAME_CONTRACT_TYPE"] == "Cash loans").astype("int8")
    prev["IS_REVOLVING_LOANS"] = (prev["NAME_CONTRACT_TYPE"] == "Revolving loans").astype("int8")
    
    # ─── Payment status ───
    prev["IS_REFUSED_REASON"] = (prev["CODE_REJECT_REASON"] != "XAP").astype("int8")
    prev["IS_PAYMENT_OK"] = (prev["NAME_PAYMENT_TYPE"] == "Cash through the bank").astype("int8")
    
    # ─── Aggregate to Customer Level ───
    print("   Aggregating to customer level...")
    
    prev_agg = prev.groupby("SK_ID_CURR").agg(
        # Counts
        PREV_APP_COUNT=("SK_ID_PREV", "count"),
        PREV_APPROVED_COUNT=("STATUS_APPROVED", "sum"),
        PREV_REFUSED_COUNT=("STATUS_REFUSED", "sum"),
        PREV_CANCELED_COUNT=("STATUS_CANCELED", "sum"),
        PREV_UNUSED_COUNT=("STATUS_UNUSED", "sum"),
        
        # Contract type counts
        PREV_CONSUMER_COUNT=("IS_CONSUMER_LOANS", "sum"),
        PREV_CASH_COUNT=("IS_CASH_LOANS", "sum"),
        PREV_REVOLVING_COUNT=("IS_REVOLVING_LOANS", "sum"),
        
        # Amounts
        PREV_AMT_APPLICATION_MEAN=("AMT_APPLICATION", "mean"),
        PREV_AMT_APPLICATION_MAX=("AMT_APPLICATION", "max"),
        PREV_AMT_APPLICATION_SUM=("AMT_APPLICATION", "sum"),
        
        PREV_AMT_CREDIT_MEAN=("AMT_CREDIT", "mean"),
        PREV_AMT_CREDIT_MAX=("AMT_CREDIT", "max"),
        PREV_AMT_CREDIT_SUM=("AMT_CREDIT", "sum"),
        
        PREV_AMT_ANNUITY_MEAN=("AMT_ANNUITY", "mean"),
        PREV_AMT_ANNUITY_MAX=("AMT_ANNUITY", "max"),
        
        PREV_AMT_GOODS_MEAN=("AMT_GOODS_PRICE", "mean"),
        PREV_AMT_GOODS_MAX=("AMT_GOODS_PRICE", "max"),
        
        PREV_AMT_DOWN_PAYMENT_MEAN=("AMT_DOWN_PAYMENT", "mean"),
        
        # Ratios
        PREV_CREDIT_RATIO_MEAN=("APPLICATION_CREDIT_RATIO", "mean"),
        PREV_DOWN_PAYMENT_RATIO_MEAN=("DOWN_PAYMENT_RATIO", "mean"),
        PREV_CREDIT_ANNUITY_RATIO_MEAN=("CREDIT_ANNUITY_RATIO", "mean"),
        
        # Days
        PREV_DAYS_DECISION_MEAN=("DAYS_DECISION", "mean"),
        PREV_DAYS_DECISION_MIN=("DAYS_DECISION", "min"),
        PREV_DAYS_DECISION_MAX=("DAYS_DECISION", "max"),
        
        # Interest
        PREV_RATE_DOWN_PAYMENT_MEAN=("RATE_DOWN_PAYMENT", "mean"),
        PREV_RATE_INTEREST_MEAN=("RATE_INTEREST_PRIMARY", "mean"),
        
        # Status counts
        PREV_PAYMENT_OK_COUNT=("IS_PAYMENT_OK", "sum"),
        PREV_REFUSED_REASON_COUNT=("IS_REFUSED_REASON", "sum"),
    ).reset_index()
    
    # ─── Derived Features ───
    prev_agg["PREV_APPROVAL_RATE"] = (
        prev_agg["PREV_APPROVED_COUNT"] / (prev_agg["PREV_APP_COUNT"] + 1)
    )
    prev_agg["PREV_REFUSAL_RATE"] = (
        prev_agg["PREV_REFUSED_COUNT"] / (prev_agg["PREV_APP_COUNT"] + 1)
    )
    prev_agg["PREV_CANCEL_RATE"] = (
        prev_agg["PREV_CANCELED_COUNT"] / (prev_agg["PREV_APP_COUNT"] + 1)
    )
    prev_agg["PREV_CREDIT_APPLICATION_RATIO"] = (
        prev_agg["PREV_AMT_CREDIT_SUM"] / (prev_agg["PREV_AMT_APPLICATION_SUM"] + 1)
    )
    
    print(f"   Final previous_application features: {prev_agg.shape}")
    
    return prev_agg