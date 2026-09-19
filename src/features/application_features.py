"""Feature engineering for application_train/test tables"""
import pandas as pd
import numpy as np
from typing import Optional


def create_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Create ratio features (most impactful)"""
    df = df.copy()
    
    # Credit ratios
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_INCOME_TOTAL"] + 1)
    df["CREDIT_TERM"] = df["AMT_CREDIT"] / (df["AMT_ANNUITY"] + 1)
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / (df["AMT_GOODS_PRICE"] + 1)
    
    # Income ratios
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"] + 1)
    df["INCOME_PER_CHILD"] = df["AMT_INCOME_TOTAL"] / (df["CNT_CHILDREN"] + 1)
    
    # Payment ratios
    df["ANNUITY_CREDIT_RATIO"] = df["AMT_ANNUITY"] / (df["AMT_CREDIT"] + 1)
    df["DOWN_PAYMENT_RATIO"] = (df["AMT_GOODS_PRICE"] - df["AMT_CREDIT"]) / (df["AMT_GOODS_PRICE"] + 1)
    
    # Income stability
    df["INCOME_PER_FAMILY_MEMBER"] = df["AMT_INCOME_TOTAL"] / (df["CNT_FAM_MEMBERS"] + 1)
    
    return df


def create_age_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create age and employment features"""
    df = df.copy()
    
    # Convert days to years
    df["AGE_YEARS"] = -df["DAYS_BIRTH"] / 365.25
    df["EMPLOYED_YEARS"] = -df["DAYS_EMPLOYED"] / 365.25
    df["REGISTRATION_YEARS"] = -df["DAYS_REGISTRATION"] / 365.25
    df["ID_PUBLISH_YEARS"] = -df["DAYS_ID_PUBLISH"] / 365.25
    df["PHONE_CHANGE_YEARS"] = -df["DAYS_LAST_PHONE_CHANGE"] / 365.25
    
    # Employment age ratio
    df["EMPLOYMENT_RATIO"] = df["EMPLOYED_YEARS"] / (df["AGE_YEARS"] + 1)
    
    # Age at which they started working
    df["START_WORK_AGE"] = df["AGE_YEARS"] - df["EMPLOYED_YEARS"]
    
    # Age at first ID
    df["AGE_AT_ID_PUBLISH"] = df["AGE_YEARS"] - df["ID_PUBLISH_YEARS"]
    
    # RETIREMENT AGE (65)
    df["RETIREMENT_AGE_REMAINING"] = 65 - df["AGE_YEARS"]
    
    # Employment stability score
    df["EMPLOYMENT_STABILITY"] = df["EMPLOYED_YEARS"] / (df["AGE_YEARS"] - 18 + 1)
    
    return df


def create_ext_source_features(df: pd.DataFrame) -> pd.DataFrame:
    """External source combinations — most powerful features"""
    df = df.copy()
    
    ext_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
    
    # Mean, std, min, max
    df["EXT_SOURCE_MEAN"] = df[ext_cols].mean(axis=1)
    df["EXT_SOURCE_STD"] = df[ext_cols].std(axis=1)
    df["EXT_SOURCE_MIN"] = df[ext_cols].min(axis=1)
    df["EXT_SOURCE_MAX"] = df[ext_cols].max(axis=1)
    df["EXT_SOURCE_MEDIAN"] = df[ext_cols].median(axis=1)
    
    # Product and sum
    df["EXT_SOURCE_PROD"] = df[ext_cols].prod(axis=1)
    df["EXT_SOURCE_SUM"] = df[ext_cols].sum(axis=1)
    
    # Weighted combinations
    df["EXT_SOURCE_WEIGHTED"] = (
        df["EXT_SOURCE_1"].fillna(0) * 0.2 +
        df["EXT_SOURCE_2"].fillna(0) * 0.4 +
        df["EXT_SOURCE_3"].fillna(0) * 0.4
    )
    
    # Squared (non-linear)
    for col in ext_cols:
        df[f"{col}_SQUARED"] = df[col] ** 2
    
    # Interactions
    df["EXT_1_2"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_2"]
    df["EXT_1_3"] = df["EXT_SOURCE_1"] * df["EXT_SOURCE_3"]
    df["EXT_2_3"] = df["EXT_SOURCE_2"] * df["EXT_SOURCE_3"]
    
    return df


def create_document_features(df: pd.DataFrame) -> pd.DataFrame:
    """Document flags aggregation"""
    df = df.copy()
    
    # Document flags (FLAG_DOCUMENT_*)
    doc_cols = [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]
    if doc_cols:
        df["DOCUMENT_COUNT"] = df[doc_cols].sum(axis=1)
        df["DOCUMENT_RATIO"] = df[doc_cols].mean(axis=1)
    
    # Contact flags
    contact_cols = ["FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE",
                    "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL"]
    available = [c for c in contact_cols if c in df.columns]
    if available:
        df["CONTACT_COUNT"] = df[available].sum(axis=1)
        df["CONTACT_RATIO"] = df[available].mean(axis=1)
    
    # Address flags
    addr_cols = ["FLAG_REG_MODE", "FLAG_REG_CITY", "FLAG_LIVE_REGION",
                 "FLAG_LIVE_CITY", "FLAG_EMAIL"]
    available = [c for c in addr_cols if c in df.columns]
    if available:
        df["ADDRESS_FLAGS_COUNT"] = df[available].sum(axis=1)
    
    # Document submission count
    document_prefixes = ["FLAG_DOCUMENT_"]
    all_flags = [c for c in df.columns if any(c.startswith(p) for p in document_prefixes)]
    if all_flags:
        df["TOTAL_FLAGS"] = df[all_flags].sum(axis=1)
    
    return df


def create_social_features(df: pd.DataFrame) -> pd.DataFrame:
    """Social circle features"""
    df = df.copy()
    
    # Default ratio in social circle
    if "DEF_30_CNT_SOCIAL_CIRCLE" in df.columns and "OBS_30_CNT_SOCIAL_CIRCLE" in df.columns:
        df["SOCIAL_DEFAULT_RATIO_30"] = (
            df["DEF_30_CNT_SOCIAL_CIRCLE"] / (df["OBS_30_CNT_SOCIAL_CIRCLE"] + 1)
        )
    
    if "DEF_60_CNT_SOCIAL_CIRCLE" in df.columns and "OBS_60_CNT_SOCIAL_CIRCLE" in df.columns:
        df["SOCIAL_DEFAULT_RATIO_60"] = (
            df["DEF_60_CNT_SOCIAL_CIRCLE"] / (df["OBS_60_CNT_SOCIAL_CIRCLE"] + 1)
        )
    
    return df


def create_region_features(df: pd.DataFrame) -> pd.DataFrame:
    """Regional features"""
    df = df.copy()
    
    # Region ratings
    rating_cols = ["REGION_RATING_CLIENT", "REGION_RATING_CLIENT_W_CITY"]
    
    if all(c in df.columns for c in rating_cols):
        df["REGION_RATING_MEAN"] = df[rating_cols].mean(axis=1)
        df["REGION_RATING_SUM"] = df[rating_cols].sum(axis=1)
    
    # Population × region
    if "REGION_POPULATION_RELATIVE" in df.columns and "LIVE_REGION_NOT_WORK_REGION" in df.columns:
        df["POPULATION_x_LIVE_REGION"] = (
            df["REGION_POPULATION_RELATIVE"] * df["LIVE_REGION_NOT_WORK_REGION"]
        )
    
    return df


def encode_categorical_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ordinal encoding for ordered categoricals.
    Uses .astype(str) to handle categorical dtype safely.
    """
    df = df.copy()
    
    # Education (ordered: higher = better)
    edu_map = {
        "Lower secondary": 0,
        "Secondary / secondary special": 1,
        "Incomplete higher": 2,
        "Higher education": 3,
        "Academic degree": 4,
    }
    
    if "NAME_EDUCATION_TYPE" in df.columns:
        df["EDUCATION_LEVEL"] = (
            df["NAME_EDUCATION_TYPE"].astype(str).map(edu_map).fillna(-1).astype("int8")
        )
    
    # Income type — ordered by typical stability
    income_map = {
        "Working": 3,
        "Commercial associate": 2,
        "State servant": 4,
        "Pensioner": 1,
        "Unemployed": 0,
        "Student": 0,
        "Businessman": 2,
        "Maternity leave": 0,
    }
    
    if "NAME_INCOME_TYPE" in df.columns:
        df["INCOME_TYPE_LEVEL"] = (
            df["NAME_INCOME_TYPE"].astype(str).map(income_map).fillna(-1).astype("int8")
        )
    
    # Family status
    family_map = {
        "Married": 2,
        "Single / not married": 1,
        "Civil marriage": 2,
        "Separated": 0,
        "Widow": 1,
        "Unknown": -1,
    }
    
    if "NAME_FAMILY_STATUS" in df.columns:
        df["FAMILY_STATUS_LEVEL"] = (
            df["NAME_FAMILY_STATUS"].astype(str).map(family_map).fillna(-1).astype("int8")
        )
    
    # Housing type
    housing_map = {
        "House / apartment": 3,
        "With parents": 2,
        "Municipal apartment": 1,
        "Rented apartment": 1,
        "Office apartment": 1,
        "Co-op apartment": 2,
    }
    
    if "NAME_HOUSING_TYPE" in df.columns:
        df["HOUSING_TYPE_LEVEL"] = (
            df["NAME_HOUSING_TYPE"].astype(str).map(housing_map).fillna(-1).astype("int8")
        )
    
    return df


def create_application_features(df: pd.DataFrame,
                                 drop_categorical: bool = False) -> pd.DataFrame:
    """
    Master function: create all application features.
    
    Args:
        df: Raw application dataframe
        drop_categorical: if True, drop original categorical columns
    
    Returns:
        DataFrame with engineered features
    """
    print(f"   Initial shape: {df.shape}")
    
    df = create_ratios(df)
    print(f"   After ratios: {df.shape}")
    
    df = create_age_features(df)
    print(f"   After age features: {df.shape}")
    
    df = create_ext_source_features(df)
    print(f"   After EXT_SOURCE features: {df.shape}")
    
    df = create_document_features(df)
    print(f"   After document features: {df.shape}")
    
    df = create_social_features(df)
    print(f"   After social features: {df.shape}")
    
    df = create_region_features(df)
    print(f"   After region features: {df.shape}")
    
    df = encode_categorical_ordinal(df)
    print(f"   After ordinal encoding: {df.shape}")
    
    # Handle INF values (from divisions)
    df = df.replace([np.inf, -np.inf], np.nan)
    
    if drop_categorical:
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        cat_cols = [c for c in cat_cols if c != "TARGET"]
        df = df.drop(columns=cat_cols)
        print(f"   After dropping categoricals: {df.shape}")
    
    return df