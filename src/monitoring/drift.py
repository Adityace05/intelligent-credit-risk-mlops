"""
Data and Feature Drift Monitoring
=================================

Lightweight production monitoring utilities for tabular credit-risk models:
    - Population Stability Index (PSI) for numeric and categorical features
    - Two-sample Kolmogorov-Smirnov (KS) drift test for numeric features
    - Missing-value rate shift tracking
    - Structured JSON drift report generation and CLI execution
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

logger = logging.getLogger(__name__)

PSI_WARN_THRESHOLD = 0.10
PSI_ALERT_THRESHOLD = 0.25
MISSING_SHIFT_WARN_THRESHOLD = 0.05
KS_PVALUE_THRESHOLD = 0.01
EPSILON = 1e-6


def _validate_dataframe(df: pd.DataFrame, name: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")

    if df.empty:
        raise ValueError(f"{name} cannot be empty.")


def compute_psi_numeric(
    reference: pd.Series,
    current: pd.Series,
    n_bins: int = 10,
) -> float:
    """
    Calculate Population Stability Index (PSI) for a numeric feature.

    Uses quantile bin edges derived from the reference distribution.
    """

    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2.")

    ref_vals = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=np.float64)

    cur_vals = pd.to_numeric(current, errors="coerce").to_numpy(dtype=np.float64)

    ref_vals = ref_vals[np.isfinite(ref_vals)]
    cur_vals = cur_vals[np.isfinite(cur_vals)]

    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))

    if len(edges) < 2:
        const_val = ref_vals[0]
        cur_outside = float(np.mean(cur_vals != const_val))

        if cur_outside == 0.0:
            return 0.0

        ref_dist = np.array([1.0 - EPSILON, EPSILON])

        cur_dist = np.array(
            [
                max(1.0 - cur_outside, EPSILON),
                max(cur_outside, EPSILON),
            ]
        )

        return float(np.sum((cur_dist - ref_dist) * np.log(cur_dist / ref_dist)))

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    ref_pct = np.clip(
        ref_counts / len(ref_vals),
        EPSILON,
        None,
    )

    cur_pct = np.clip(
        cur_counts / len(cur_vals),
        EPSILON,
        None,
    )

    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))

    return float(max(0.0, psi))


def compute_psi_categorical(
    reference: pd.Series,
    current: pd.Series,
) -> float:
    """Calculate Population Stability Index (PSI) for a categorical feature."""

    ref_str = reference.astype("string").fillna("__MISSING__")
    cur_str = current.astype("string").fillna("__MISSING__")

    ref_freq = ref_str.value_counts(normalize=True)
    cur_freq = cur_str.value_counts(normalize=True)

    categories = sorted(set(ref_freq.index) | set(cur_freq.index))

    if not categories:
        return 0.0

    ref_pct = np.array(
        [max(float(ref_freq.get(cat, 0.0)), EPSILON) for cat in categories]
    )

    cur_pct = np.array(
        [max(float(cur_freq.get(cat, 0.0)), EPSILON) for cat in categories]
    )

    ref_pct /= ref_pct.sum()
    cur_pct /= cur_pct.sum()

    psi = np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))

    return float(max(0.0, psi))


def _classify_psi(psi: float) -> str:
    if psi >= PSI_ALERT_THRESHOLD:
        return "ALERT"

    if psi >= PSI_WARN_THRESHOLD:
        return "WARN"

    return "OK"


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    n_bins: int = 10,
) -> dict[str, Any]:
    """
    Compare current inference/batch data against a reference dataset.

    Returns a structured dictionary suitable for CI gates, dashboards,
    and JSON artifact storage.
    """

    _validate_dataframe(reference_df, "reference_df")
    _validate_dataframe(current_df, "current_df")

    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise ValueError("n_bins must be an integer of at least 2.")

    if feature_columns is None:
        feature_columns = [
            col for col in reference_df.columns if col in current_df.columns
        ]
    else:
        if not isinstance(feature_columns, list):
            raise TypeError("feature_columns must be a list.")

        if not all(isinstance(col, str) and col for col in feature_columns):
            raise ValueError("Feature column names must be non-empty strings.")

        if len(feature_columns) != len(set(feature_columns)):
            raise ValueError("Duplicate feature columns detected.")

        missing_ref = set(feature_columns) - set(reference_df.columns)
        missing_cur = set(feature_columns) - set(current_df.columns)

        if missing_ref:
            raise ValueError(
                f"Reference DataFrame missing columns: " f"{sorted(missing_ref)[:10]}"
            )

        if missing_cur:
            raise ValueError(
                f"Current DataFrame missing columns: " f"{sorted(missing_cur)[:10]}"
            )

    if not feature_columns:
        raise ValueError("No overlapping feature columns available for drift analysis.")

    per_feature: dict[str, dict[str, Any]] = {}

    alert_features: list[str] = []
    warn_features: list[str] = []

    for column in feature_columns:

        ref_col = reference_df[column]
        cur_col = current_df[column]

        ref_missing = float(ref_col.isna().mean())
        cur_missing = float(cur_col.isna().mean())

        missing_shift = abs(cur_missing - ref_missing)

        is_numeric = (
            pd.api.types.is_numeric_dtype(ref_col)
            and pd.api.types.is_numeric_dtype(cur_col)
            and not pd.api.types.is_bool_dtype(ref_col)
            and not pd.api.types.is_bool_dtype(cur_col)
        )

        if is_numeric:

            psi = compute_psi_numeric(
                ref_col,
                cur_col,
                n_bins=n_bins,
            )

            ref_finite = pd.to_numeric(
                ref_col,
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            cur_finite = pd.to_numeric(
                cur_col,
                errors="coerce",
            ).to_numpy(dtype=np.float64)

            ref_finite = ref_finite[np.isfinite(ref_finite)]
            cur_finite = cur_finite[np.isfinite(cur_finite)]

            if len(ref_finite) > 0 and len(cur_finite) > 0:

                ks_res = ks_2samp(
                    ref_finite,
                    cur_finite,
                )

                ks_stat = float(ks_res.statistic)
                ks_pvalue = float(ks_res.pvalue)

            else:
                ks_stat = 0.0
                ks_pvalue = 1.0

            feature_type = "numeric"

        else:

            psi = compute_psi_categorical(
                ref_col,
                cur_col,
            )

            ks_stat = None
            ks_pvalue = None

            feature_type = "categorical"

        # ----------------------------------------------------
        # Classify feature drift
        # ----------------------------------------------------

        status = _classify_psi(psi)

        # Missing-value shift produces at least a warning.
        if status == "OK" and missing_shift >= MISSING_SHIFT_WARN_THRESHOLD:
            status = "WARN"

        # KS test detects statistically significant numeric drift.
        if status == "OK" and ks_pvalue is not None and ks_pvalue < KS_PVALUE_THRESHOLD:
            status = "WARN"

        # ----------------------------------------------------
        # Collect feature status
        # ----------------------------------------------------

        if status == "ALERT":
            alert_features.append(column)

        elif status == "WARN":
            warn_features.append(column)

        # ----------------------------------------------------
        # Store feature report
        # ----------------------------------------------------

        per_feature[column] = {
            "type": feature_type,
            "psi": round(psi, 6),
            "status": status,
            "reference_missing_rate": round(ref_missing, 6),
            "current_missing_rate": round(cur_missing, 6),
            "missing_rate_shift": round(missing_shift, 6),
            "ks_statistic": (round(ks_stat, 6) if ks_stat is not None else None),
            "ks_pvalue": (round(ks_pvalue, 6) if ks_pvalue is not None else None),
        }

    # --------------------------------------------------------
    # Overall drift status
    # --------------------------------------------------------

    overall_status = "ALERT" if alert_features else ("WARN" if warn_features else "OK")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "n_features_checked": len(feature_columns),
        "n_alert_features": len(alert_features),
        "n_warn_features": len(warn_features),
        "alert_features": alert_features,
        "warn_features": warn_features,
        "thresholds": {
            "psi_warn": PSI_WARN_THRESHOLD,
            "psi_alert": PSI_ALERT_THRESHOLD,
            "missing_shift_warn": MISSING_SHIFT_WARN_THRESHOLD,
            "ks_pvalue": KS_PVALUE_THRESHOLD,
        },
        "features": per_feature,
    }
