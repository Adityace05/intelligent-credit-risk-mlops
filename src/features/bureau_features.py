"""Feature engineering for bureau and bureau_balance tables"""
import pandas as pd
import numpy as np


def create_bureau_features(bureau: pd.DataFrame,
                            bureau_balance: pd.DataFrame) -> pd.DataFrame:
    """
    Create customer-level bureau features.
    
    Args:
        bureau: Raw bureau.csv (~1.7M rows)
        bureau_balance: Raw bureau_balance.csv (~27M rows)
    
    Returns:
        DataFrame with SK_ID_CURR + aggregated features
    """
    print(f"   Bureau raw: {bureau.shape}")
    print(f"   Bureau balance raw: {bureau_balance.shape}")
    
    # ─── Bureau Balance Aggregations ───
    print("   Aggregating bureau_balance...")
    
    # Status encoding: C=closed, X=unknown, 0-5=days past due
    bb = bureau_balance.copy()
    bb["STATUS_NUM"] = bb["STATUS"].map({
        "C": 0, "X": 0, "0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5
    }).fillna(0)
    
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
        BB_STATUS_MEAN=("STATUS_NUM", "mean"),
        BB_STATUS_MAX=("STATUS_NUM", "max"),
        BB_STATUS_SUM=("STATUS_NUM", "sum"),
        BB_STATUS_STD=("STATUS_NUM", "std"),
    ).reset_index()
    
    bb_agg["BB_IS_DPD"] = (bb_agg["BB_STATUS_MAX"] >= 1).astype("int8")
    bb_agg["BB_IS_SEVERE_DPD"] = (bb_agg["BB_STATUS_MAX"] >= 3).astype("int8")
    
    # ─── Merge bureau_balance agg into bureau ───
    bureau = bureau.merge(bb_agg, on="SK_ID_BUREAU", how="left")
    
    # ─── Bureau Feature Engineering ───
    print("   Engineering bureau features...")
    
    # Active vs closed
    bureau["CREDIT_ACTIVE_IS_ACTIVE"] = (bureau["CREDIT_ACTIVE"] == "Active").astype("int8")
    bureau["CREDIT_ACTIVE_IS_CLOSED"] = (bureau["CREDIT_ACTIVE"] == "Closed").astype("int8")
    
    # Credit type flags
    bureau["CREDIT_TYPE_IS_CONSUMER"] = (bureau["CREDIT_TYPE"] == "Consumer credit").astype("int8")
    bureau["CREDIT_TYPE_IS_CARD"] = (bureau["CREDIT_TYPE"] == "Credit card").astype("int8")
    bureau["CREDIT_TYPE_IS_MORTGAGE"] = (bureau["CREDIT_TYPE"] == "Mortgage").astype("int8")
    
    # Overdue flags
    bureau["IS_OVERDUE"] = (bureau["CREDIT_DAY_OVERDUE"] > 0).astype("int8")
    bureau["AMT_CREDIT_SUM_DEBT_RATIO"] = (
        bureau["AMT_CREDIT_SUM_DEBT"] / (bureau["AMT_CREDIT_SUM"] + 1)
    )
    bureau["AMT_CREDIT_SUM_OVERDUE_RATIO"] = (
        bureau["AMT_CREDIT_SUM_OVERDUE"] / (bureau["AMT_CREDIT_SUM"] + 1)
    )
    
    # ─── Aggregate to Customer Level ───
    print("   Aggregating to customer level...")
    
    bureau_agg = bureau.groupby("SK_ID_CURR").agg(
        # Counts
        BUREAU_LOAN_COUNT=("SK_ID_BUREAU", "count"),
        BUREAU_ACTIVE_COUNT=("CREDIT_ACTIVE_IS_ACTIVE", "sum"),
        BUREAU_CLOSED_COUNT=("CREDIT_ACTIVE_IS_CLOSED", "sum"),
        BUREAU_CONSUMER_COUNT=("CREDIT_TYPE_IS_CONSUMER", "sum"),
        BUREAU_CARD_COUNT=("CREDIT_TYPE_IS_CARD", "sum"),
        BUREAU_MORTGAGE_COUNT=("CREDIT_TYPE_IS_MORTGAGE", "sum"),
        BUREAU_OVERDUE_COUNT=("IS_OVERDUE", "sum"),
        
        # Credit amounts
        BUREAU_CREDIT_SUM_MEAN=("AMT_CREDIT_SUM", "mean"),
        BUREAU_CREDIT_SUM_MAX=("AMT_CREDIT_SUM", "max"),
        BUREAU_CREDIT_SUM_SUM=("AMT_CREDIT_SUM", "sum"),
        BUREAU_CREDIT_SUM_STD=("AMT_CREDIT_SUM", "std"),
        
        # Credit debt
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
        
        # Duration
        BUREAU_DAYS_CREDIT_MEAN=("DAYS_CREDIT", "mean"),
        BUREAU_DAYS_CREDIT_MIN=("DAYS_CREDIT", "min"),
        BUREAU_DAYS_CREDIT_MAX=("DAYS_CREDIT", "max"),
        
        # End dates
        BUREAU_DAYS_CREDIT_ENDDATE_MEAN=("DAYS_CREDIT_ENDDATE", "mean"),
        BUREAU_DAYS_ENDDATE_FACT_MEAN=("DAYS_ENDDATE_FACT", "mean"),
        BUREAU_DAYS_CREDIT_UPDATE_MEAN=("DAYS_CREDIT_UPDATE", "mean"),
        
        # Ratios
        BUREAU_DEBT_RATIO_MEAN=("AMT_CREDIT_SUM_DEBT_RATIO", "mean"),
        BUREAU_OVERDUE_RATIO_MEAN=("AMT_CREDIT_SUM_OVERDUE_RATIO", "mean"),
        BUREAU_OVERDUE_RATIO_MAX=("AMT_CREDIT_SUM_OVERDUE_RATIO", "max"),
        
        # Bureau balance
        BB_STATUS_MEAN_AGG=("BB_STATUS_MEAN", "mean"),
        BB_STATUS_MAX_AGG=("BB_STATUS_MAX", "max"),
        BB_DPD_COUNT=("BB_IS_DPD", "sum"),
        BB_SEVERE_DPD_COUNT=("BB_IS_SEVERE_DPD", "sum"),
    ).reset_index()
    
    # ─── Derived Features ───
    bureau_agg["BUREAU_ACTIVE_RATIO"] = (
        bureau_agg["BUREAU_ACTIVE_COUNT"] / (bureau_agg["BUREAU_LOAN_COUNT"] + 1)
    )
    bureau_agg["BUREAU_OVERDUE_RATIO_COUNT"] = (
        bureau_agg["BUREAU_OVERDUE_COUNT"] / (bureau_agg["BUREAU_LOAN_COUNT"] + 1)
    )
    bureau_agg["BUREAU_AVG_DEBT_RATIO"] = (
        bureau_agg["BUREAU_DEBT_SUM"] / (bureau_agg["BUREAU_CREDIT_SUM_SUM"] + 1)
    )
    bureau_agg["BUREAU_AVG_OVERDUE_RATIO"] = (
        bureau_agg["BUREAU_OVERDUE_SUM"] / (bureau_agg["BUREAU_CREDIT_SUM_SUM"] + 1)
    )
    bureau_agg["BUREAU_DPD_RATIO"] = (
        bureau_agg["BB_DPD_COUNT"] / (bureau_agg["BUREAU_LOAN_COUNT"] + 1)
    )
    
    print(f"   Final bureau features: {bureau_agg.shape}")
    
    return bureau_agg