"""
Model evaluation utilities for the Credit Risk MLOps project.

Provides:
- Input validation
- Classification metrics
- ROC-AUC and Average Precision
- KS statistic
- Lift at K
- Confusion matrix
- Probability calibration metrics
- Metric reporting

Designed to handle imbalanced classification datasets and
edge cases such as single-class evaluation data.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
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


# ---------------------------------------------------------
# Input validation
# ---------------------------------------------------------


def _validate_inputs(
    y_true: Any,
    y_pred_proba: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate actual labels and predicted probabilities.

    Parameters
    ----------
    y_true:
        Actual binary target values.

    y_pred_proba:
        Predicted probabilities for the positive class.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Validated labels and probabilities.
    """

    y_true = np.asarray(y_true).reshape(-1)
    y_pred_proba = np.asarray(y_pred_proba, dtype=np.float64).reshape(-1)

    if len(y_true) == 0:
        raise ValueError("Evaluation data cannot be empty.")

    if len(y_true) != len(y_pred_proba):
        raise ValueError(
            "y_true and y_pred_proba must contain the same number of samples."
        )

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("y_true must contain only binary labels: 0 and 1.")

    if not np.all(np.isfinite(y_pred_proba)):
        raise ValueError("Predicted probabilities contain NaN or infinite values.")

    if np.any(y_pred_proba < 0) or np.any(y_pred_proba > 1):
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    return y_true.astype(np.int32), y_pred_proba


def _validate_threshold(threshold: float) -> float:
    """Validate the classification threshold."""

    threshold = float(threshold)

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be a finite number.")

    if not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between 0 and 1.")

    return threshold


# ---------------------------------------------------------
# KS Statistic
# ---------------------------------------------------------


def ks_statistic(
    y_true: Any,
    y_pred_proba: Any,
) -> float | None:
    """
    Calculate the Kolmogorov-Smirnov statistic.

    KS measures the maximum separation between the cumulative
    distributions of positive and negative observations.

    A higher KS value generally indicates better separation.

    Returns
    -------
    float | None
        KS statistic between 0 and 1.
        Returns None when the evaluation data contains only
        one target class.
    """

    y_true, y_pred_proba = _validate_inputs(y_true, y_pred_proba)

    positives = np.sum(y_true == 1)
    negatives = np.sum(y_true == 0)

    if positives == 0 or negatives == 0:
        logger.warning(
            "KS statistic cannot be calculated because only one target class exists."
        )
        return None

    order = np.argsort(-y_pred_proba)

    sorted_labels = y_true[order]

    cumulative_positives = np.cumsum(sorted_labels == 1) / positives
    cumulative_negatives = np.cumsum(sorted_labels == 0) / negatives

    ks_value = np.max(np.abs(cumulative_positives - cumulative_negatives))

    return float(ks_value)


# ---------------------------------------------------------
# Lift at K
# ---------------------------------------------------------


def lift_at_k(
    y_true: Any,
    y_pred_proba: Any,
    k: float = 0.10,
) -> float | None:
    """
    Calculate lift among the top K fraction of predictions.

    Example
    -------
    If lift@10% = 3.5, the top 10% highest-risk applicants
    have 3.5 times the default rate of the overall population.

    Parameters
    ----------
    y_true:
        Actual binary labels.

    y_pred_proba:
        Predicted probabilities.

    k:
        Fraction of observations to evaluate.

    Returns
    -------
    float | None
        Lift value. Returns None when the overall population
        contains no positive observations.
    """

    y_true, y_pred_proba = _validate_inputs(y_true, y_pred_proba)

    k = float(k)

    if not np.isfinite(k) or not 0 < k <= 1:
        raise ValueError("k must be greater than 0 and at most 1.")

    overall_positive_rate = float(np.mean(y_true == 1))

    if overall_positive_rate == 0:
        logger.warning(
            "Lift cannot be calculated because there are no positive observations."
        )
        return None

    n_samples = len(y_true)

    top_k_count = max(1, int(np.ceil(n_samples * k)))

    sorted_indices = np.argsort(-y_pred_proba)

    top_k_indices = sorted_indices[:top_k_count]

    top_k_labels = y_true[top_k_indices]

    top_k_positive_rate = float(np.mean(top_k_labels == 1))

    lift = top_k_positive_rate / overall_positive_rate

    return float(lift)


# ---------------------------------------------------------
# Main Evaluation Function
# ---------------------------------------------------------


def evaluate_model(
    y_true: Any,
    y_pred_proba: Any,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """
    Evaluate a binary classification model.

    Parameters
    ----------
    y_true:
        Actual binary target labels.

    y_pred_proba:
        Predicted probabilities for the positive class.

    threshold:
        Probability threshold used to classify observations.

    Returns
    -------
    dict
        Dictionary containing classification, ranking,
        calibration, and business-oriented metrics.
    """

    y_true, y_pred_proba = _validate_inputs(
        y_true,
        y_pred_proba,
    )

    threshold = _validate_threshold(threshold)

    y_pred = (y_pred_proba >= threshold).astype(np.int32)

    # -----------------------------------------------------
    # Confusion Matrix
    # -----------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    # -----------------------------------------------------
    # Basic Classification Metrics
    # -----------------------------------------------------

    accuracy = accuracy_score(y_true, y_pred)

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

    # -----------------------------------------------------
    # Additional Classification Metrics
    # -----------------------------------------------------

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    negative_predictive_value = tn / (tn + fn) if (tn + fn) > 0 else 0.0

    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    # -----------------------------------------------------
    # Ranking Metrics
    # -----------------------------------------------------

    unique_classes = np.unique(y_true)

    if len(unique_classes) == 2:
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

    else:
        logger.warning(
            "ROC-AUC, Average Precision and KS are unavailable "
            "because evaluation data contains only one target class."
        )

        roc_auc = None
        average_precision = None
        ks = None

    # -----------------------------------------------------
    # Business-Oriented Metrics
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

    # -----------------------------------------------------
    # Probability Calibration Metrics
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
    # Final Metrics Dictionary
    # -----------------------------------------------------

    metrics = {
        # Threshold information
        "threshold": float(threshold),
        # Classification metrics
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        # Additional classification metrics
        "specificity": float(specificity),
        "negative_predictive_value": float(negative_predictive_value),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        # Ranking metrics
        "roc_auc": (float(roc_auc) if roc_auc is not None else None),
        "average_precision": (
            float(average_precision) if average_precision is not None else None
        ),
        "ks": (float(ks) if ks is not None else None),
        # Business metrics
        "lift_at_10": (float(lift_10) if lift_10 is not None else None),
        "lift_at_20": (float(lift_20) if lift_20 is not None else None),
        # Probability calibration
        "brier_score": float(brier_score),
        "log_loss": float(probability_log_loss),
        # Confusion matrix
        "confusion_matrix": cm.tolist(),
        # Individual confusion matrix values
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

    return metrics


# ---------------------------------------------------------
# Metric Printing
# ---------------------------------------------------------


def print_metrics(
    metrics: dict[str, Any],
    model_name: str = "Model",
) -> None:
    """
    Print evaluation metrics in a readable format.
    """

    print("\n" + "=" * 65)
    print(f"{model_name.upper()} - MODEL EVALUATION")
    print("=" * 65)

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
        ],
        "BUSINESS METRICS": [
            "lift_at_10",
            "lift_at_20",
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
        print("-" * 65)

        for metric_name in metric_names:

            if metric_name not in metrics:
                continue

            value = metrics[metric_name]

            formatted_name = metric_name.replace("_", " ").title()

            if value is None:
                formatted_value = "Not available"

            elif isinstance(value, (float, np.floating)):
                formatted_value = f"{value:.6f}"

            else:
                formatted_value = str(value)

            print(f"{formatted_name:<35}: {formatted_value}")

    print("\nOTHER INFORMATION")
    print("-" * 65)

    print(f"{'Threshold':<35}: {metrics.get('threshold', 'N/A')}")
    print(f"{'Total Samples':<35}: {metrics.get('total_samples', 'N/A')}")
    print(f"{'Positive Samples':<35}: {metrics.get('positive_samples', 'N/A')}")
    print(f"{'Negative Samples':<35}: {metrics.get('negative_samples', 'N/A')}")

    print("\n" + "=" * 65)


# ---------------------------------------------------------
# Metric Comparison
# ---------------------------------------------------------


def compare_metrics(
    metrics_dict: dict[str, dict[str, Any]],
    metrics_to_compare: list[str] | None = None,
) -> None:
    """
    Compare evaluation metrics across multiple models.

    Parameters
    ----------
    metrics_dict:
        Dictionary containing model names and their metrics.

    metrics_to_compare:
        Metrics to include in the comparison.
    """

    if not metrics_dict:
        raise ValueError("metrics_dict cannot be empty.")

    if metrics_to_compare is None:
        metrics_to_compare = [
            "roc_auc",
            "average_precision",
            "f1",
            "precision",
            "recall",
            "ks",
            "lift_at_10",
            "lift_at_20",
            "brier_score",
        ]

    model_names = list(metrics_dict.keys())

    column_width = 18

    print("\n" + "=" * (35 + column_width * len(model_names)))
    print("MODEL COMPARISON")
    print("=" * (35 + column_width * len(model_names)))

    header = f"{'Metric':<30}"

    for model_name in model_names:
        header += f"{model_name[:column_width - 2]:>{column_width}}"

    print(header)
    print("-" * (35 + column_width * len(model_names)))

    for metric_name in metrics_to_compare:

        row = f"{metric_name.replace('_', ' ').title():<30}"

        for model_name in model_names:

            value = metrics_dict[model_name].get(metric_name)

            if value is None:
                formatted_value = "N/A"

            elif isinstance(value, (int, float, np.integer, np.floating)):
                formatted_value = f"{value:.5f}"

            else:
                formatted_value = str(value)

            row += f"{formatted_value:>{column_width}}"

        print(row)

    print("=" * (35 + column_width * len(model_names)))
