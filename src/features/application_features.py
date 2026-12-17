"""
Application-level feature engineering for Home Credit Default Risk.

Feature groups:
    1. Financial ratios
    2. Age and employment features
    3. External source features
    4. Document and contact features
    5. Social circle features
    6. Regional features
    7. Ordinal categorical encoding

All functions return a new DataFrame and preserve the
original input DataFrame.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# =========================================================
# CONSTANTS
# =========================================================

DAYS_EMPLOYED_ANOMALY = 365243

EXTERNAL_SOURCE_COLUMNS = [
    "EXT_SOURCE_1",
    "EXT_SOURCE_2",
    "EXT_SOURCE_3",
]

CONTACT_COLUMNS = [
    "FLAG_MOBIL",
    "FLAG_EMP_PHONE",
    "FLAG_WORK_PHONE",
    "FLAG_CONT_MOBILE",
    "FLAG_PHONE",
    "FLAG_EMAIL",
]

ADDRESS_FLAG_COLUMNS = [
    "REG_REGION_NOT_LIVE_REGION",
    "REG_REGION_NOT_WORK_REGION",
    "LIVE_REGION_NOT_WORK_REGION",
    "REG_CITY_NOT_LIVE_CITY",
    "REG_CITY_NOT_WORK_CITY",
    "LIVE_CITY_NOT_WORK_CITY",
]

DOCUMENT_PREFIX = "FLAG_DOCUMENT_"


# =========================================================
# GENERAL HELPERS
# =========================================================


def _safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """
    Perform safe element-wise division.

    Zero denominators and infinite results are converted
    to NaN rather than infinity.
    """

    numerator = pd.to_numeric(
        numerator,
        errors="coerce",
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce",
    )

    denominator = denominator.replace(
        0,
        np.nan,
    )

    result = numerator / denominator

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def _numeric_column(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    """
    Return a numeric version of a column.

    Missing or non-numeric values become NaN.
    """

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def _add_feature_if_available(
    df: pd.DataFrame,
    feature_name: str,
    numerator: str,
    denominator: str,
) -> None:
    """Create a ratio feature when both source columns exist."""

    if numerator not in df.columns:
        return

    if denominator not in df.columns:
        return

    df[feature_name] = _safe_divide(
        _numeric_column(df, numerator),
        _numeric_column(df, denominator),
    )


def _clean_infinite_values(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Replace positive and negative infinity with NaN."""

    numeric_columns = df.select_dtypes(include=[np.number]).columns

    if len(numeric_columns) > 0:

        df[numeric_columns] = df[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    return df


# =========================================================
# 1. FINANCIAL RATIO FEATURES
# =========================================================


def create_ratios(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate financial ratio features.

    Features:
        CREDIT_INCOME_RATIO
        ANNUITY_INCOME_RATIO
        CREDIT_TERM
        CREDIT_GOODS_RATIO
        INCOME_PER_PERSON
        INCOME_PER_CHILD
        ANNUITY_CREDIT_RATIO
        DOWN_PAYMENT_RATIO
        INCOME_PER_FAMILY_MEMBER
    """

    df = df.copy()

    # -----------------------------------------------------
    # Credit ratios
    # -----------------------------------------------------

    _add_feature_if_available(
        df,
        "CREDIT_INCOME_RATIO",
        "AMT_CREDIT",
        "AMT_INCOME_TOTAL",
    )

    _add_feature_if_available(
        df,
        "ANNUITY_INCOME_RATIO",
        "AMT_ANNUITY",
        "AMT_INCOME_TOTAL",
    )

    _add_feature_if_available(
        df,
        "CREDIT_TERM",
        "AMT_CREDIT",
        "AMT_ANNUITY",
    )

    _add_feature_if_available(
        df,
        "CREDIT_GOODS_RATIO",
        "AMT_CREDIT",
        "AMT_GOODS_PRICE",
    )

    # -----------------------------------------------------
    # Income ratios
    # -----------------------------------------------------

    if "AMT_INCOME_TOTAL" in df.columns and "CNT_FAM_MEMBERS" in df.columns:

        df["INCOME_PER_PERSON"] = _safe_divide(
            _numeric_column(df, "AMT_INCOME_TOTAL"),
            _numeric_column(df, "CNT_FAM_MEMBERS"),
        )

        # Retained for backward compatibility with the
        # existing feature definitions.
        df["INCOME_PER_FAMILY_MEMBER"] = df["INCOME_PER_PERSON"]

    if "AMT_INCOME_TOTAL" in df.columns and "CNT_CHILDREN" in df.columns:

        df["INCOME_PER_CHILD"] = _safe_divide(
            _numeric_column(df, "AMT_INCOME_TOTAL"),
            _numeric_column(df, "CNT_CHILDREN"),
        )

    # -----------------------------------------------------
    # Payment ratios
    # -----------------------------------------------------

    _add_feature_if_available(
        df,
        "ANNUITY_CREDIT_RATIO",
        "AMT_ANNUITY",
        "AMT_CREDIT",
    )

    if "AMT_GOODS_PRICE" in df.columns and "AMT_CREDIT" in df.columns:

        goods_price = _numeric_column(
            df,
            "AMT_GOODS_PRICE",
        )

        credit_amount = _numeric_column(
            df,
            "AMT_CREDIT",
        )

        df["DOWN_PAYMENT_RATIO"] = _safe_divide(
            goods_price - credit_amount,
            goods_price,
        )

    return _clean_infinite_values(df)


# =========================================================
# 2. AGE AND EMPLOYMENT FEATURES
# =========================================================


def create_age_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate age and employment-related features.

    Important:
        DAYS_EMPLOYED = 365243 is a special placeholder
        indicating that employment duration is unavailable.

        It is converted to NaN before calculating
        employment-related features.
    """

    df = df.copy()

    # -----------------------------------------------------
    # Convert days into years
    # -----------------------------------------------------

    if "DAYS_BIRTH" in df.columns:

        df["AGE_YEARS"] = -_numeric_column(df, "DAYS_BIRTH") / 365.25

        # Age should be positive and realistic.
        df.loc[
            (df["AGE_YEARS"] <= 0) | (df["AGE_YEARS"] > 120),
            "AGE_YEARS",
        ] = np.nan

    if "DAYS_EMPLOYED" in df.columns:

        employed_days = _numeric_column(
            df,
            "DAYS_EMPLOYED",
        )

        # Handle Home Credit employment anomaly.
        employed_days = employed_days.replace(
            DAYS_EMPLOYED_ANOMALY,
            np.nan,
        )

        df["EMPLOYED_YEARS"] = -employed_days / 365.25

        df.loc[
            df["EMPLOYED_YEARS"] < 0,
            "EMPLOYED_YEARS",
        ] = np.nan

    if "DAYS_REGISTRATION" in df.columns:

        registration_days = _numeric_column(
            df,
            "DAYS_REGISTRATION",
        )

        df["REGISTRATION_YEARS"] = -registration_days / 365.25

        df.loc[
            df["REGISTRATION_YEARS"] < 0,
            "REGISTRATION_YEARS",
        ] = np.nan

    if "DAYS_ID_PUBLISH" in df.columns:

        id_days = _numeric_column(
            df,
            "DAYS_ID_PUBLISH",
        )

        df["ID_PUBLISH_YEARS"] = -id_days / 365.25

        df.loc[
            df["ID_PUBLISH_YEARS"] < 0,
            "ID_PUBLISH_YEARS",
        ] = np.nan

    if "DAYS_LAST_PHONE_CHANGE" in df.columns:

        phone_days = _numeric_column(
            df,
            "DAYS_LAST_PHONE_CHANGE",
        )

        df["PHONE_CHANGE_YEARS"] = -phone_days / 365.25

        df.loc[
            df["PHONE_CHANGE_YEARS"] < 0,
            "PHONE_CHANGE_YEARS",
        ] = np.nan

    # -----------------------------------------------------
    # Employment-related features
    # -----------------------------------------------------

    if "EMPLOYED_YEARS" in df.columns and "AGE_YEARS" in df.columns:

        df["EMPLOYMENT_RATIO"] = _safe_divide(
            df["EMPLOYED_YEARS"],
            df["AGE_YEARS"],
        )

        df["START_WORK_AGE"] = df["AGE_YEARS"] - df["EMPLOYED_YEARS"]

        df["EMPLOYMENT_STABILITY"] = _safe_divide(
            df["EMPLOYED_YEARS"],
            df["AGE_YEARS"] - 18,
        )

        # Remove impossible values.
        df.loc[
            df["START_WORK_AGE"] < 0,
            "START_WORK_AGE",
        ] = np.nan

        df.loc[
            df["EMPLOYMENT_RATIO"] > 1,
            "EMPLOYMENT_RATIO",
        ] = np.nan

        df.loc[
            df["EMPLOYMENT_STABILITY"] > 1,
            "EMPLOYMENT_STABILITY",
        ] = np.nan

    # -----------------------------------------------------
    # Age at ID publication
    # -----------------------------------------------------

    if "AGE_YEARS" in df.columns and "ID_PUBLISH_YEARS" in df.columns:

        df["AGE_AT_ID_PUBLISH"] = df["AGE_YEARS"] - df["ID_PUBLISH_YEARS"]

        df.loc[
            df["AGE_AT_ID_PUBLISH"] < 0,
            "AGE_AT_ID_PUBLISH",
        ] = np.nan

    # -----------------------------------------------------
    # Retirement feature
    # -----------------------------------------------------

    if "AGE_YEARS" in df.columns:

        df["RETIREMENT_AGE_REMAINING"] = 65 - df["AGE_YEARS"]

        df["RETIREMENT_AGE_REMAINING"] = df["RETIREMENT_AGE_REMAINING"].clip(lower=0)

    return _clean_infinite_values(df)


# =========================================================
# 3. EXTERNAL SOURCE FEATURES
# =========================================================


def create_ext_source_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate features from external credit scoring sources.

    Uses whichever EXT_SOURCE columns are available.
    """

    df = df.copy()

    available_columns = [
        column for column in EXTERNAL_SOURCE_COLUMNS if column in df.columns
    ]

    if not available_columns:
        return df

    ext_data = df[available_columns].apply(
        pd.to_numeric,
        errors="coerce",
    )

    # -----------------------------------------------------
    # Statistical features
    # -----------------------------------------------------

    df["EXT_SOURCE_MEAN"] = ext_data.mean(axis=1)

    df["EXT_SOURCE_STD"] = ext_data.std(axis=1)

    df["EXT_SOURCE_MIN"] = ext_data.min(axis=1)

    df["EXT_SOURCE_MAX"] = ext_data.max(axis=1)

    df["EXT_SOURCE_MEDIAN"] = ext_data.median(axis=1)

    df["EXT_SOURCE_SUM"] = ext_data.sum(
        axis=1,
        min_count=1,
    )

    df["EXT_SOURCE_PROD"] = ext_data.prod(
        axis=1,
        min_count=1,
    )

    # -----------------------------------------------------
    # Weighted combination
    # -----------------------------------------------------

    weights = {
        "EXT_SOURCE_1": 0.2,
        "EXT_SOURCE_2": 0.4,
        "EXT_SOURCE_3": 0.4,
    }

    weighted_sum = pd.Series(
        0.0,
        index=df.index,
    )

    available_weight = pd.Series(
        0.0,
        index=df.index,
    )

    for column in available_columns:

        weight = weights[column]

        values = ext_data[column]

        weighted_sum += values.fillna(0) * weight

        available_weight += values.notna().astype(float) * weight

    # Normalize using the weights available for each row.
    df["EXT_SOURCE_WEIGHTED"] = _safe_divide(
        weighted_sum,
        available_weight,
    )

    # -----------------------------------------------------
    # Non-linear features
    # -----------------------------------------------------

    for column in available_columns:

        df[f"{column}_SQUARED"] = ext_data[column] ** 2

    # -----------------------------------------------------
    # Interaction features
    # -----------------------------------------------------

    interaction_pairs = [
        ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_1_2"),
        ("EXT_SOURCE_1", "EXT_SOURCE_3", "EXT_1_3"),
        ("EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_2_3"),
    ]

    for first, second, feature_name in interaction_pairs:

        if first in ext_data.columns and second in ext_data.columns:

            df[feature_name] = ext_data[first] * ext_data[second]

    return _clean_infinite_values(df)


# =========================================================
# 4. DOCUMENT AND CONTACT FEATURES
# =========================================================


def create_document_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate document, contact and address flag features.
    """

    df = df.copy()

    # -----------------------------------------------------
    # Document flags
    # -----------------------------------------------------

    document_columns = [
        column for column in df.columns if column.startswith(DOCUMENT_PREFIX)
    ]

    if document_columns:

        document_data = df[document_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        df["DOCUMENT_COUNT"] = document_data.sum(
            axis=1,
            min_count=1,
        )

        df["DOCUMENT_RATIO"] = document_data.mean(
            axis=1,
        )

        # Retained for compatibility with the old pipeline.
        df["TOTAL_FLAGS"] = df["DOCUMENT_COUNT"]

    # -----------------------------------------------------
    # Contact flags
    # -----------------------------------------------------

    available_contact_columns = [
        column for column in CONTACT_COLUMNS if column in df.columns
    ]

    if available_contact_columns:

        contact_data = df[available_contact_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        df["CONTACT_COUNT"] = contact_data.sum(
            axis=1,
            min_count=1,
        )

        df["CONTACT_RATIO"] = contact_data.mean(
            axis=1,
        )

    # -----------------------------------------------------
    # Address flags
    # -----------------------------------------------------

    available_address_columns = [
        column for column in ADDRESS_FLAG_COLUMNS if column in df.columns
    ]

    if available_address_columns:

        address_data = df[available_address_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        df["ADDRESS_FLAGS_COUNT"] = address_data.sum(
            axis=1,
            min_count=1,
        )

    return df


# =========================================================
# 5. SOCIAL CIRCLE FEATURES
# =========================================================


def create_social_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate social-circle default ratio features."""

    df = df.copy()

    _add_feature_if_available(
        df,
        "SOCIAL_DEFAULT_RATIO_30",
        "DEF_30_CNT_SOCIAL_CIRCLE",
        "OBS_30_CNT_SOCIAL_CIRCLE",
    )

    _add_feature_if_available(
        df,
        "SOCIAL_DEFAULT_RATIO_60",
        "DEF_60_CNT_SOCIAL_CIRCLE",
        "OBS_60_CNT_SOCIAL_CIRCLE",
    )

    return df


# =========================================================
# 6. REGIONAL FEATURES
# =========================================================


def create_region_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate regional and population-related features."""

    df = df.copy()

    # -----------------------------------------------------
    # Regional rating features
    # -----------------------------------------------------

    rating_columns = [
        "REGION_RATING_CLIENT",
        "REGION_RATING_CLIENT_W_CITY",
    ]

    available_rating_columns = [
        column for column in rating_columns if column in df.columns
    ]

    if available_rating_columns:

        rating_data = df[available_rating_columns].apply(
            pd.to_numeric,
            errors="coerce",
        )

        df["REGION_RATING_MEAN"] = rating_data.mean(axis=1)

        df["REGION_RATING_SUM"] = rating_data.sum(
            axis=1,
            min_count=1,
        )

    # -----------------------------------------------------
    # Population and region interaction
    # -----------------------------------------------------

    if (
        "REGION_POPULATION_RELATIVE" in df.columns
        and "LIVE_REGION_NOT_WORK_REGION" in df.columns
    ):

        df["POPULATION_x_LIVE_REGION"] = _numeric_column(
            df,
            "REGION_POPULATION_RELATIVE",
        ) * _numeric_column(
            df,
            "LIVE_REGION_NOT_WORK_REGION",
        )

    return _clean_infinite_values(df)


# =========================================================
# 7. ORDINAL CATEGORICAL ENCODING
# =========================================================


def encode_categorical_ordinal(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Encode selected categorical columns using domain-based
    ordinal mappings.

    Unknown and missing categories receive -1.

    Original categorical columns are preserved.
    """

    df = df.copy()

    # -----------------------------------------------------
    # Education
    # -----------------------------------------------------

    edu_map = {
        "Lower secondary": 0,
        "Secondary / secondary special": 1,
        "Incomplete higher": 2,
        "Higher education": 3,
        "Academic degree": 4,
    }

    if "NAME_EDUCATION_TYPE" in df.columns:

        df["EDUCATION_LEVEL"] = (
            df["NAME_EDUCATION_TYPE"]
            .astype("string")
            .map(edu_map)
            .fillna(-1)
            .astype("int8")
        )

    # -----------------------------------------------------
    # Income type
    # -----------------------------------------------------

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
            df["NAME_INCOME_TYPE"]
            .astype("string")
            .map(income_map)
            .fillna(-1)
            .astype("int8")
        )

    # -----------------------------------------------------
    # Family status
    # -----------------------------------------------------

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
            df["NAME_FAMILY_STATUS"]
            .astype("string")
            .map(family_map)
            .fillna(-1)
            .astype("int8")
        )

    # -----------------------------------------------------
    # Housing type
    # -----------------------------------------------------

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
            df["NAME_HOUSING_TYPE"]
            .astype("string")
            .map(housing_map)
            .fillna(-1)
            .astype("int8")
        )

    return df


# =========================================================
# MASTER APPLICATION FEATURE PIPELINE
# =========================================================


def create_application_features(
    df: pd.DataFrame,
    drop_categorical: bool = False,
) -> pd.DataFrame:
    """
    Generate all application-level engineered features.

    Parameters
    ----------
    df:
        Raw application DataFrame.

    drop_categorical:
        If True, remove original categorical columns after
        generating ordinal features.

        TARGET is always preserved.

    Returns
    -------
    pd.DataFrame
        DataFrame containing original and engineered features.
    """

    if not isinstance(df, pd.DataFrame):

        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:

        raise ValueError("Cannot generate features from an empty DataFrame.")

    if df.columns.duplicated().any():

        duplicate_columns = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(
            f"Input contains duplicate column names: " f"{duplicate_columns}"
        )

    logger.info(
        "Starting application feature engineering. " "Initial shape: %s",
        df.shape,
    )

    print(f"   Initial shape: {df.shape}")

    # -----------------------------------------------------
    # 1. Financial ratios
    # -----------------------------------------------------

    df = create_ratios(df)

    print(f"   After ratios: {df.shape}")

    # -----------------------------------------------------
    # 2. Age and employment
    # -----------------------------------------------------

    df = create_age_features(df)

    print(f"   After age features: {df.shape}")

    # -----------------------------------------------------
    # 3. External source features
    # -----------------------------------------------------

    df = create_ext_source_features(df)

    print(f"   After EXT_SOURCE features: {df.shape}")

    # -----------------------------------------------------
    # 4. Document and contact features
    # -----------------------------------------------------

    df = create_document_features(df)

    print(f"   After document features: {df.shape}")

    # -----------------------------------------------------
    # 5. Social features
    # -----------------------------------------------------

    df = create_social_features(df)

    print(f"   After social features: {df.shape}")

    # -----------------------------------------------------
    # 6. Regional features
    # -----------------------------------------------------

    df = create_region_features(df)

    print(f"   After region features: {df.shape}")

    # -----------------------------------------------------
    # 7. Ordinal encoding
    # -----------------------------------------------------

    df = encode_categorical_ordinal(df)

    print(f"   After ordinal encoding: {df.shape}")

    # -----------------------------------------------------
    # 8. Handle infinite values
    # -----------------------------------------------------

    df = _clean_infinite_values(df)

    # -----------------------------------------------------
    # 9. Optional categorical removal
    # -----------------------------------------------------

    if drop_categorical:

        categorical_columns = df.select_dtypes(
            include=["object", "category", "string"]
        ).columns.tolist()

        categorical_columns = [
            column for column in categorical_columns if column != "TARGET"
        ]

        df = df.drop(
            columns=categorical_columns,
            errors="ignore",
        )

        print(f"   After dropping categoricals: {df.shape}")

    logger.info(
        "Application feature engineering completed. " "Final shape: %s",
        df.shape,
    )

    return df
