"""
Model evaluation utilities for the Credit Risk MLOps project.

Provides:
    - Input validation
    - Classification metrics
    - ROC-AUC and Average Precision
    - Gini coefficient
    - KS statistic
    - Lift at K
    - Recall at K
    - Confusion matrix
    - Probability calibration metrics
    - Metric reporting
    - Model comparison

Designed for imbalanced binary classification datasets.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# =========================================================
# INPUT VALIDATION
# =========================================================


def _validate_inputs(
    y_true: Any,
    y_pred_proba: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate actual labels and predicted probabilities.

    Args:
        y_true:
            Actual binary labels.

        y_pred_proba:
            Predicted probability of the positive class.
            Must be a one-dimensional array.

    Returns:
        Validated labels and probabilities.
    """

    # -----------------------------------------------------
    # Validate actual labels
    # -----------------------------------------------------

    y_true = np.asarray(y_true)

    if y_true.ndim == 2 and y_true.shape[1] == 1:
        y_true = y_true.ravel()

    elif y_true.ndim != 1:
        raise ValueError(
            "y_true must be a one-dimensional array " "or a single-column array."
        )

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    # Convert labels safely to numeric values.
    try:

        y_true_numeric = pd.to_numeric(
            pd.Series(y_true),
            errors="coerce",
        )

    except (TypeError, ValueError) as exc:

        raise ValueError("y_true must contain numeric binary labels.") from exc

    if y_true_numeric.isna().any():

        raise ValueError("y_true contains missing or non-numeric values.")

    y_true_numeric = y_true_numeric.to_numpy(dtype=np.float64)

    if not np.isfinite(y_true_numeric).all():

        raise ValueError("y_true contains infinite values.")

    if not np.isin(
        y_true_numeric,
        [0, 1],
    ).all():

        raise ValueError("y_true must contain only binary labels: 0 and 1.")

    # -----------------------------------------------------
    # Validate predicted probabilities
    # -----------------------------------------------------

    y_pred_proba = np.asarray(y_pred_proba)

    if y_pred_proba.ndim == 2 and y_pred_proba.shape[1] == 1:
        y_pred_proba = y_pred_proba.ravel()

    elif y_pred_proba.ndim != 1:

        raise ValueError(
            "y_pred_proba must be one-dimensional and "
            "contain probabilities for the positive class. "
            "For predict_proba output, select the positive "
            "class column explicitly."
        )

    try:

        y_pred_proba = y_pred_proba.astype(np.float64)

    except (TypeError, ValueError) as exc:

        raise ValueError("Predicted probabilities must be numeric.") from exc

    if len(y_true_numeric) != len(y_pred_proba):

        raise ValueError(
            "y_true and y_pred_proba must contain " "the same number of samples."
        )

    if not np.isfinite(y_pred_proba).all():

        raise ValueError("Predicted probabilities contain NaN or infinite values.")

    if np.any((y_pred_proba < 0) | (y_pred_proba > 1)):

        raise ValueError("Predicted probabilities must be between 0 and 1.")

    return (
        y_true_numeric.astype(np.int32),
        y_pred_proba,
    )


# =========================================================
# THRESHOLD VALIDATION
# =========================================================


def _validate_threshold(
    threshold: float,
) -> float:
    """Validate the classification threshold."""

    try:

        threshold = float(threshold)

    except (TypeError, ValueError) as exc:

        raise ValueError("Threshold must be numeric.") from exc

    if not np.isfinite(threshold):

        raise ValueError("Threshold must be a finite number.")

    if not 0 <= threshold <= 1:

        raise ValueError("Threshold must be between 0 and 1.")

    return threshold


# =========================================================
# TOP-K VALIDATION
# =========================================================


def _validate_fraction(
    k: float,
) -> float:
    """Validate a top-K fraction."""

    try:

        k = float(k)

    except (TypeError, ValueError) as exc:

        raise ValueError("k must be numeric.") from exc

    if not np.isfinite(k) or not 0 < k <= 1:

        raise ValueError("k must be greater than 0 and at most 1.")

    return k


# =========================================================
# TOP-K SELECTION
# =========================================================


def _get_top_k_indices(
    y_pred_proba: np.ndarray,
    k: float,
) -> np.ndarray:
    """
    Return indices of the highest-risk observations.

    Uses stable sorting so tied scores are handled
    deterministically for a fixed input ordering.
    """

    top_k_count = max(
        1,
        int(np.ceil(len(y_pred_proba) * k)),
    )

    sorted_indices = np.argsort(
        -y_pred_proba,
        kind="mergesort",
    )

    return sorted_indices[:top_k_count]


# =========================================================
# KS STATISTIC
# =========================================================


def ks_statistic(
    y_true: Any,
    y_pred_proba: Any,
) -> float | None:
    """
    Calculate the Kolmogorov-Smirnov statistic.

    KS measures the maximum separation between the
    cumulative distributions of positive and negative
    observations.

    Returns:
        KS value between 0 and 1.
        None when only one target class exists.

    Equal prediction scores are evaluated together to
    avoid artificially inflating KS due to tied scores.
    """

    y_true, y_pred_proba = _validate_inputs(
        y_true,
        y_pred_proba,
    )

    positives = np.sum(y_true == 1)

    negatives = np.sum(y_true == 0)

    if positives == 0 or negatives == 0:

        logger.warning(
            "KS cannot be calculated because only one " "target class exists."
        )

        return None

    order = np.argsort(
        -y_pred_proba,
        kind="mergesort",
    )

    sorted_scores = y_pred_proba[order]

    sorted_labels = y_true[order]

    cumulative_positives = np.cumsum(sorted_labels == 1) / positives

    cumulative_negatives = np.cumsum(sorted_labels == 0) / negatives

    # Evaluate cumulative distributions only at the
    # end of each group of identical prediction scores.
    group_end = np.r_[
        sorted_scores[:-1] != sorted_scores[1:],
        True,
    ]

    differences = np.abs(
        cumulative_positives[group_end] - cumulative_negatives[group_end]
    )

    return float(np.max(differences))


# =========================================================
# LIFT AT K
# =========================================================


def lift_at_k(
    y_true: Any,
    y_pred_proba: Any,
    k: float = 0.10,
) -> float | None:
    """
    Calculate lift among the top K fraction of predictions.

    Example:
        Lift@10% = 3.5 means that the highest-risk 10%
        have 3.5 times the overall default rate.
    """

    y_true, y_pred_proba = _validate_inputs(
        y_true,
        y_pred_proba,
    )

    k = _validate_fraction(k)

    overall_positive_rate = float(np.mean(y_true == 1))

    if overall_positive_rate == 0:

        logger.warning(
            "Lift cannot be calculated because there " "are no positive observations."
        )

        return None

    top_indices = _get_top_k_indices(
        y_pred_proba,
        k,
    )

    top_k_positive_rate = float(np.mean(y_true[top_indices] == 1))

    return float(top_k_positive_rate / overall_positive_rate)


# =========================================================
# RECALL AT K
# =========================================================


def recall_at_k(
    y_true: Any,
    y_pred_proba: Any,
    k: float = 0.10,
) -> float | None:
    """
    Calculate the proportion of actual defaulters captured
    within the top K fraction of highest-risk applicants.

    Example:
        Recall@10% = 0.40 means the highest-risk 10%
        contains 40% of all actual defaulters.
    """

    y_true, y_pred_proba = _validate_inputs(
        y_true,
        y_pred_proba,
    )

    k = _validate_fraction(k)

    total_positives = int(np.sum(y_true == 1))

    if total_positives == 0:
        return None

    top_indices = _get_top_k_indices(
        y_pred_proba,
        k,
    )

    captured_positives = int(np.sum(y_true[top_indices] == 1))

    return float(captured_positives / total_positives)


# =========================================================
# GINI COEFFICIENT
# =========================================================


def gini_coefficient(
    y_true: Any,
    y_pred_proba: Any,
) -> float | None:
    """
    Calculate the Gini coefficient.

    Gini = 2 * ROC-AUC - 1

    Range:
        0 = Random ranking.
        1 = Perfect ranking.
    """

    y_true, y_pred_proba = _validate_inputs(
        y_true,
        y_pred_proba,
    )

    if len(np.unique(y_true)) < 2:
        return None

    auc = roc_auc_score(
        y_true,
        y_pred_proba,
    )

    return float(2 * auc - 1)


# =========================================================
# MAIN EVALUATION FUNCTION
# =========================================================


def evaluate_model(
    y_true: Any,
    y_pred_proba: Any,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Evaluate a binary classification model.

    Metrics:

        Classification:
            - Accuracy
            - Balanced Accuracy
            - Precision
            - Recall
            - F1
            - Specificity

        Ranking:
            - ROC-AUC
            - Gini
            - Average Precision
            - KS

        Business:
            - Lift@10%
            - Lift@20%
            - Recall@10%
            - Recall@20%

        Calibration:
            - Brier Score
            - Log Loss
    """

    y_true, y_pred_proba = _validate_inputs(
        y_true,
        y_pred_proba,
    )

    threshold = _validate_threshold(threshold)

    y_pred = (y_pred_proba >= threshold).astype(np.int32)

    # -----------------------------------------------------
    # CONFUSION MATRIX
    # -----------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    # -----------------------------------------------------
    # CLASSIFICATION METRICS
    # -----------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_true,
        y_pred,
    )

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    negative_predictive_value = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # -----------------------------------------------------
    # RANKING METRICS
    # -----------------------------------------------------

    if len(np.unique(y_true)) == 2:

        roc_auc = roc_auc_score(
            y_true,
            y_pred_proba,
        )

        average_precision = average_precision_score(
            y_true,
            y_pred_proba,
        )

        ks = ks_statistic(
            y_true,
            y_pred_proba,
        )

        gini = gini_coefficient(
            y_true,
            y_pred_proba,
        )

    else:

        logger.warning(
            "ROC-AUC, Average Precision, KS and Gini "
            "are unavailable because evaluation data "
            "contains only one target class."
        )

        roc_auc = None

        average_precision = None

        ks = None

        gini = None

    # -----------------------------------------------------
    # BUSINESS METRICS
    # -----------------------------------------------------

    lift_10 = lift_at_k(
        y_true,
        y_pred_proba,
        k=0.10,
    )

    lift_20 = lift_at_k(
        y_true,
        y_pred_proba,
        k=0.20,
    )

    recall_10 = recall_at_k(
        y_true,
        y_pred_proba,
        k=0.10,
    )

    recall_20 = recall_at_k(
        y_true,
        y_pred_proba,
        k=0.20,
    )

    # -----------------------------------------------------
    # CALIBRATION METRICS
    # -----------------------------------------------------

    brier_score = brier_score_loss(
        y_true,
        y_pred_proba,
    )

    probability_log_loss = log_loss(
        y_true,
        y_pred_proba,
        labels=[0, 1],
    )

    # -----------------------------------------------------
    # FINAL METRICS
    # -----------------------------------------------------

    metrics = {
        # Threshold
        "threshold": float(threshold),
        # Classification
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        # Additional classification
        "specificity": float(specificity),
        "negative_predictive_value": float(negative_predictive_value),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        # Ranking
        "roc_auc": (float(roc_auc) if roc_auc is not None else None),
        "average_precision": (
            float(average_precision) if average_precision is not None else None
        ),
        "ks": (float(ks) if ks is not None else None),
        "gini": (float(gini) if gini is not None else None),
        # Business
        "lift_at_10": (float(lift_10) if lift_10 is not None else None),
        "lift_at_20": (float(lift_20) if lift_20 is not None else None),
        "recall_at_10": (float(recall_10) if recall_10 is not None else None),
        "recall_at_20": (float(recall_20) if recall_20 is not None else None),
        # Calibration
        "brier_score": float(brier_score),
        "log_loss": float(probability_log_loss),
        # Confusion matrix
        "confusion_matrix": cm.tolist(),
        # Confusion matrix components
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        # Dataset information
        "total_samples": int(len(y_true)),
        "positive_samples": int(np.sum(y_true == 1)),
        "negative_samples": int(np.sum(y_true == 0)),
        "positive_rate": float(np.mean(y_true == 1)),
    }

    # -----------------------------------------------------
    # BACKWARD-COMPATIBLE METRIC ALIASES
    # -----------------------------------------------------

    metrics.update(
        {
            "ks_statistic": metrics["ks"],
            "lift_at_10pct": metrics["lift_at_10"],
            "lift_at_20pct": metrics["lift_at_20"],
        }
    )

    return metrics


# =========================================================
# METRIC PRINTING
# =========================================================


def print_metrics(
    metrics: dict[str, Any],
    model_name: str = "Model",
) -> None:
    """Print evaluation metrics in a readable format."""

    if not isinstance(metrics, dict):

        raise TypeError("metrics must be a dictionary.")

    print("\n" + "=" * 75)

    print(f"{model_name.upper()} - MODEL EVALUATION")

    print("=" * 75)

    sections = {
        "CLASSIFICATION METRICS": [
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1",
            "specificity",
            "negative_predictive_value",
        ],
        "RANKING METRICS": [
            "roc_auc",
            "average_precision",
            "ks",
            "gini",
        ],
        "BUSINESS METRICS": [
            "lift_at_10",
            "lift_at_20",
            "recall_at_10",
            "recall_at_20",
        ],
        "PROBABILITY METRICS": [
            "brier_score",
            "log_loss",
        ],
        "ERROR ANALYSIS": [
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        ],
    }

    for section_name, metric_names in sections.items():

        print(f"\n{section_name}")

        print("-" * 75)

        for metric_name in metric_names:

            if metric_name not in metrics:
                continue

            value = metrics[metric_name]

            formatted_name = metric_name.replace("_", " ").title()

            if value is None:

                formatted_value = "Not available"

            elif isinstance(
                value,
                (float, np.floating),
            ):

                formatted_value = f"{value:.6f}"

            else:

                formatted_value = str(value)

            print(f"{formatted_name:<35}: {formatted_value}")

    print("\nOTHER INFORMATION")

    print("-" * 75)

    print(f"{'Threshold':<35}: " f"{metrics.get('threshold', 'N/A')}")

    print(f"{'Total Samples':<35}: " f"{metrics.get('total_samples', 'N/A')}")

    print(f"{'Positive Samples':<35}: " f"{metrics.get('positive_samples', 'N/A')}")

    print(f"{'Negative Samples':<35}: " f"{metrics.get('negative_samples', 'N/A')}")

    print("\n" + "=" * 75)


# =========================================================
# METRIC COMPARISON
# =========================================================


def compare_metrics(
    metrics_dict: dict[str, dict[str, Any]],
    metrics_to_compare: list[str] | None = None,
) -> None:
    """
    Compare evaluation metrics across multiple models.

    Args:
        metrics_dict:
            Dictionary containing model names and metrics.

        metrics_to_compare:
            Metrics to include in the comparison.
    """

    if not isinstance(metrics_dict, dict):

        raise TypeError("metrics_dict must be a dictionary.")

    if not metrics_dict:

        raise ValueError("metrics_dict cannot be empty.")

    for model_name, metrics in metrics_dict.items():

        if not isinstance(metrics, dict):

            raise TypeError(f"Metrics for {model_name} must be a dictionary.")

    if metrics_to_compare is None:

        metrics_to_compare = [
            "roc_auc",
            "average_precision",
            "gini",
            "f1",
            "precision",
            "recall",
            "ks",
            "lift_at_10",
            "lift_at_20",
            "recall_at_10",
            "recall_at_20",
            "brier_score",
        ]

    model_names = list(metrics_dict.keys())

    column_width = max(
        18,
        max(len(str(name)) for name in model_names) + 2,
    )

    table_width = 32 + column_width * len(model_names)

    print("\n" + "=" * table_width)

    print("MODEL COMPARISON")

    print("=" * table_width)

    header = f"{'Metric':<30}"

    for model_name in model_names:

        header += f"{str(model_name)[:column_width - 2]:>{column_width}}"

    print(header)

    print("-" * table_width)

    for metric_name in metrics_to_compare:

        row = f"{metric_name.replace('_', ' ').title():<30}"

        for model_name in model_names:

            value = metrics_dict[model_name].get(metric_name)

            if value is None:

                formatted_value = "N/A"

            elif isinstance(
                value,
                (int, float, np.integer, np.floating),
            ):

                if not np.isfinite(value):

                    formatted_value = "N/A"

                else:

                    formatted_value = f"{value:.5f}"

            else:

                formatted_value = str(value)

            row += f"{formatted_value:>{column_width}}"

        print(row)

    print("=" * table_width)
