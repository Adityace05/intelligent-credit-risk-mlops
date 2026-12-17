"""
Application-level feature engineering for Home Credit Default Risk.

Feature groups:
    1. Financial ratios
    2. Age and employment features
    3. External source features
    4. Document and contact features
    5. Social circle features
    6. Regional features
    7. Education ordinal encoding

All functions return a new DataFrame and preserve the
original input DataFrame.
"""

from __future__ import annotations

import logging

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


def _numeric_column(
    df: pd.DataFrame,
    column: str,
) -> pd.Series:
    """Convert a column to numeric, coercing invalid values to NaN."""

    return pd.to_numeric(
        df[column],
        errors="coerce",
    )


def _safe_divide(
    numerator: pd.Series,
    denominator: pd.Series,
) -> pd.Series:
    """
    Perform safe element-wise division.

    Zero denominators and infinite results become NaN.
    """

    numerator = pd.to_numeric(
        numerator,
        errors="coerce",
    )

    denominator = pd.to_numeric(
        denominator,
        errors="coerce",
    )

    denominator = denominator.replace(0, np.nan)

    result = numerator / denominator

    return result.replace(
        [np.inf, -np.inf],
        np.nan,
    )


def _add_feature_if_available(
    df: pd.DataFrame,
    feature_name: str,
    numerator: str,
    denominator: str,
) -> None:
    """Create a ratio only when both input columns are available."""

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

    if len(numeric_columns):
        df[numeric_columns] = df[numeric_columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )

    return df


def _validate_input(
    df: pd.DataFrame,
) -> None:
    """Validate the input DataFrame."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot generate features from an empty DataFrame.")

    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()

        raise ValueError(f"Duplicate column names detected: {duplicates}")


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
        INCOME_PER_FAMILY_MEMBER
        INCOME_PER_CHILD
        ANNUITY_CREDIT_RATIO
        DOWN_PAYMENT_RATIO
    """

    df = df.copy()

    # Credit-related ratios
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

    _add_feature_if_available(
        df,
        "ANNUITY_CREDIT_RATIO",
        "AMT_ANNUITY",
        "AMT_CREDIT",
    )

    # Income per family member
    if {
        "AMT_INCOME_TOTAL",
        "CNT_FAM_MEMBERS",
    }.issubset(df.columns):

        income = _numeric_column(
            df,
            "AMT_INCOME_TOTAL",
        )

        family_members = _numeric_column(
            df,
            "CNT_FAM_MEMBERS",
        )

        df["INCOME_PER_PERSON"] = _safe_divide(
            income,
            family_members,
        )

        df["INCOME_PER_FAMILY_MEMBER"] = df["INCOME_PER_PERSON"]

    # Income per child
    if {
        "AMT_INCOME_TOTAL",
        "CNT_CHILDREN",
    }.issubset(df.columns):

        df["INCOME_PER_CHILD"] = _safe_divide(
            _numeric_column(df, "AMT_INCOME_TOTAL"),
            _numeric_column(df, "CNT_CHILDREN"),
        )

    # Down payment ratio
    if {
        "AMT_GOODS_PRICE",
        "AMT_CREDIT",
    }.issubset(df.columns):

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

    Home Credit uses 365243 as a special DAYS_EMPLOYED
    placeholder. It is treated as missing.
    """

    df = df.copy()

    # Age in years
    if "DAYS_BIRTH" in df.columns:

        days_birth = _numeric_column(
            df,
            "DAYS_BIRTH",
        )

        df["AGE_YEARS"] = -days_birth / 365.25

        df.loc[
            (df["AGE_YEARS"] <= 0) | (df["AGE_YEARS"] > 120),
            "AGE_YEARS",
        ] = np.nan

    # Employment duration
    if "DAYS_EMPLOYED" in df.columns:

        employed_days = _numeric_column(
            df,
            "DAYS_EMPLOYED",
        )

        employed_days = employed_days.replace(
            DAYS_EMPLOYED_ANOMALY,
            np.nan,
        )

        df["EMPLOYED_YEARS"] = -employed_days / 365.25

        df.loc[
            df["EMPLOYED_YEARS"] < 0,
            "EMPLOYED_YEARS",
        ] = np.nan

    # Registration duration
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

    # ID publication duration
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

    # Phone change duration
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

    # Employment-related ratios
    if {
        "EMPLOYED_YEARS",
        "AGE_YEARS",
    }.issubset(df.columns):

        df["EMPLOYMENT_RATIO"] = _safe_divide(
            df["EMPLOYED_YEARS"],
            df["AGE_YEARS"],
        )

        df["START_WORK_AGE"] = df["AGE_YEARS"] - df["EMPLOYED_YEARS"]

        df["EMPLOYMENT_STABILITY"] = _safe_divide(
            df["EMPLOYED_YEARS"],
            df["AGE_YEARS"] - 18,
        )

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

    # Age at ID publication
    if {
        "AGE_YEARS",
        "ID_PUBLISH_YEARS",
    }.issubset(df.columns):

        df["AGE_AT_ID_PUBLISH"] = df["AGE_YEARS"] - df["ID_PUBLISH_YEARS"]

        df.loc[
            df["AGE_AT_ID_PUBLISH"] < 0,
            "AGE_AT_ID_PUBLISH",
        ] = np.nan

    # Approximate years until retirement
    if "AGE_YEARS" in df.columns:

        df["RETIREMENT_AGE_REMAINING"] = (65 - df["AGE_YEARS"]).clip(lower=0)

    return _clean_infinite_values(df)


# =========================================================
# 3. EXTERNAL SOURCE FEATURES
# =========================================================


def create_ext_source_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generate features from external credit scoring sources.

    Includes:
        Statistical aggregations
        Weighted score
        Missing source count
        Non-linear transformations
        Pairwise interactions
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

    # Statistical aggregations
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

    # Number of available external scores
    df["EXT_SOURCE_COUNT"] = ext_data.notna().sum(axis=1)

    df["EXT_SOURCE_MISSING_COUNT"] = (
        len(EXTERNAL_SOURCE_COLUMNS) - df["EXT_SOURCE_COUNT"]
    )

    # Weighted average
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

    df["EXT_SOURCE_WEIGHTED"] = _safe_divide(
        weighted_sum,
        available_weight,
    )

    # Squared features
    for column in available_columns:

        df[f"{column}_SQUARED"] = ext_data[column] ** 2

    # Pairwise interactions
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
    """Generate document, contact and address flag features."""

    df = df.copy()

    # Document features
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

        # Backward compatibility
        df["TOTAL_FLAGS"] = df["DOCUMENT_COUNT"]

    # Contact features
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

    # Address features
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

    return _clean_infinite_values(df)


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

    return _clean_infinite_values(df)


# =========================================================
# 6. REGIONAL FEATURES
# =========================================================


def create_region_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate regional and population-related features."""

    df = df.copy()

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

    # Population and regional interaction
    if {
        "REGION_POPULATION_RELATIVE",
        "LIVE_REGION_NOT_WORK_REGION",
    }.issubset(df.columns):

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
    Encode genuinely ordered categorical features.

    Only education is encoded because its categories have
    a meaningful educational progression.

    Nominal categories such as income type, family status
    and housing type remain categorical.
    """

    df = df.copy()

    education_map = {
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
            .map(education_map)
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
        Original and engineered features.
    """

    _validate_input(df)

    logger.info(
        "Starting application feature engineering. Initial shape: %s",
        df.shape,
    )

    original_shape = df.shape

    # 1. Financial ratios
    df = create_ratios(df)

    # 2. Age and employment
    df = create_age_features(df)

    # 3. External source features
    df = create_ext_source_features(df)

    # 4. Document and contact features
    df = create_document_features(df)

    # 5. Social features
    df = create_social_features(df)

    # 6. Regional features
    df = create_region_features(df)

    # 7. Ordinal encoding
    df = encode_categorical_ordinal(df)

    # 8. Clean infinite values
    df = _clean_infinite_values(df)

    # 9. Optional categorical removal
    if drop_categorical:

        categorical_columns = df.select_dtypes(
            include=["object", "category", "string"],
        ).columns.tolist()

        categorical_columns = [
            column for column in categorical_columns if column != "TARGET"
        ]

        df = df.drop(
            columns=categorical_columns,
            errors="ignore",
        )

    logger.info(
        "Application feature engineering completed. "
        "Initial shape: %s, final shape: %s",
        original_shape,
        df.shape,
    )

    return df
