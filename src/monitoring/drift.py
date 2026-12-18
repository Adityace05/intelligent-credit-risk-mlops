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
    Returns 0.0 if either series has no finite values or reference has
    fewer than two unique finite values and identical support.
    """

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")

    ref_vals = pd.to_numeric(reference, errors="coerce").to_numpy(dtype=np.float64)
    cur_vals = pd.to_numeric(current, errors="coerce").to_numpy(dtype=np.float64)

    ref_vals = ref_vals[np.isfinite(ref_vals)]
    cur_vals = cur_vals[np.isfinite(cur_vals)]

    if len(ref_vals) == 0 or len(cur_vals) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref_vals, quantiles))

    if len(edges) < 2:
        # Reference is constant; check whether current values stay equal.
        const_val = ref_vals[0]
        cur_outside = float(np.mean(cur_vals != const_val))
        if cur_outside == 0.0:
            return 0.0
        ref_dist = np.array([1.0 - EPSILON, EPSILON])
        cur_dist = np.array([max(1.0 - cur_outside, EPSILON), max(cur_outside, EPSILON)])
        return float(np.sum((cur_dist - ref_dist) * np.log(cur_dist / ref_dist)))

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref_vals, bins=edges)
    cur_counts, _ = np.histogram(cur_vals, bins=edges)

    ref_pct = np.clip(ref_counts / len(ref_vals), EPSILON, None)
    cur_pct = np.clip(cur_counts / len(cur_vals), EPSILON, None)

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

    ref_pct = np.array([max(float(ref_freq.get(cat, 0.0)), EPSILON) for cat in categories])
    cur_pct = np.array([max(float(cur_freq.get(cat, 0.0)), EPSILON) for cat in categories])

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

    if feature_columns is None:
        feature_columns = [
            col for col in reference_df.columns if col in current_df.columns
        ]
    else:
        missing_ref = set(feature_columns) - set(reference_df.columns)
        missing_cur = set(feature_columns) - set(current_df.columns)
        if missing_ref:
            raise ValueError(f"Reference DataFrame missing columns: {sorted(missing_ref)[:10]}")
        if missing_cur:
            raise ValueError(f"Current DataFrame missing columns: {sorted(missing_cur)[:10]}")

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
            psi = compute_psi_numeric(ref_col, cur_col, n_bins=n_bins)
            ref_finite = pd.to_numeric(ref_col, errors="coerce").dropna().to_numpy(dtype=np.float64)
            cur_finite = pd.to_numeric(cur_col, errors="coerce").dropna().to_numpy(dtype=np.float64)
            ref_finite = ref_finite[np.isfinite(ref_finite)]
            cur_finite = cur_finite[np.isfinite(cur_finite)]

            if len(ref_finite) > 0 and len(cur_finite) > 0:
                ks_res = ks_2samp(ref_finite, cur_finite)
                ks_stat = float(ks_res.statistic)
                ks_pvalue = float(ks_res.pvalue)
            else:
                ks_stat = 0.0
                ks_pvalue = 1.0

            feature_type = "numeric"
        else:
            psi = compute_psi_categorical(ref_col, cur_col)
            ks_stat = None
            ks_pvalue = None
            feature_type = "categorical"

        status = _classify_psi(psi)
        if status == "OK" and missing_shift >= MISSING_SHIFT_WARN_THRESHOLD:
            status = "WARN"

        if status == "ALERT":
            alert_features.append(column)
        elif status == "WARN":
            warn_features.append(column)

        per_feature[column] = {
            "type": feature_type,
            "psi": round(psi, 6),
            "status": status,
            "reference_missing_rate": round(ref_missing, 6),
            "current_missing_rate": round(cur_missing, 6),
            "missing_rate_shift": round(missing_shift, 6),
            "ks_statistic": round(ks_stat, 6) if ks_stat is not None else None,
            "ks_pvalue": round(ks_pvalue, 6) if ks_pvalue is not None else None,
        }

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


def save_drift_report(report: dict[str, Any], output_path: str | Path) -> Path:
    """Save a drift report atomically as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return path


def _load_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file format '{suffix}'. Use .parquet or .csv.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run feature drift monitoring.")
    parser.add_argument("--reference", type=Path, required=True, help="Reference dataset path.")
    parser.add_argument("--current", type=Path, required=True, help="Current dataset path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/drift_report.json"),
        help="Output JSON report path.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    ref_df = _load_table(args.reference)
    cur_df = _load_table(args.current)
    report = generate_drift_report(ref_df, cur_df)
    saved = save_drift_report(report, args.output)
    logger.info(
        "Drift report saved to %s | Status=%s | Alerts=%d | Warnings=%d",
        saved,
        report["overall_status"],
        report["n_alert_features"],
        report["n_warn_features"],
    )


if __name__ == "__main__":
    main()
