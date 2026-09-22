"""Evaluation metrics for credit risk models"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    f1_score, precision_score, recall_score,
    confusion_matrix, average_precision_score,
)


def evaluate_model(y_true: np.ndarray, y_pred_proba: np.ndarray,
                    threshold: float = 0.5) -> dict:
    """
    Compute all evaluation metrics.
    
    Args:
        y_true: True labels (0/1)
        y_pred_proba: Predicted probabilities for class 1
        threshold: Classification threshold
    
    Returns:
        Dict with all metrics
    """
    y_pred = (y_pred_proba >= threshold).astype(int)
    
    # Standard metrics
    auc = roc_auc_score(y_true, y_pred_proba)
    ap = average_precision_score(y_true, y_pred_proba)
    f1 = f1_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    
    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # KS statistic (banking standard)
    ks = ks_statistic(y_true, y_pred_proba)
    
    # Lift @ top 10%
    lift_10 = lift_at_k(y_true, y_pred_proba, k=0.10)
    lift_20 = lift_at_k(y_true, y_pred_proba, k=0.20)
    
    return {
        "roc_auc": float(auc),
        "avg_precision": float(ap),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
        "ks_statistic": float(ks),
        "lift_at_10pct": float(lift_10),
        "lift_at_20pct": float(lift_20),
        "confusion_matrix": {
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        },
    }


def ks_statistic(y_true: np.ndarray, y_pred_proba: np.ndarray) -> float:
    """
    KS (Kolmogorov-Smirnov) statistic.
    Range: 0 to 1. Higher is better. Banking standard.
    """
    df = pd.DataFrame({"y": y_true, "p": y_pred_proba})
    df = df.sort_values("p", ascending=False).reset_index(drop=True)
    
    total_pos = (y_true == 1).sum()
    total_neg = (y_true == 0).sum()
    
    df["cum_pos"] = (df["y"] == 1).cumsum() / total_pos
    df["cum_neg"] = (df["y"] == 0).cumsum() / total_neg
    
    ks = (df["cum_pos"] - df["cum_neg"]).abs().max()
    return float(ks)


def lift_at_k(y_true: np.ndarray, y_pred_proba: np.ndarray, k: float = 0.10) -> float:
    """
    Lift at top k% of predictions.
    If lift@10% = 3.0, top 10% captures 3x more defaults than random.
    """
    n = len(y_true)
    n_top = int(n * k)
    
    # Sort by predicted prob
    order = np.argsort(-y_pred_proba)
    top_true = y_true[order[:n_top]]
    
    # Default rate in top k%
    top_rate = top_true.mean()
    # Overall default rate
    overall_rate = y_true.mean()
    
    if overall_rate == 0:
        return 0.0
    
    return float(top_rate / overall_rate)


def print_metrics(metrics: dict, prefix: str = ""):
    """Pretty print metrics"""
    print(f"\n{prefix}📊 Model Performance:")
    print(f"   ROC-AUC:        {metrics['roc_auc']:.4f}  ⭐")
    print(f"   Avg Precision:  {metrics['avg_precision']:.4f}")
    print(f"   KS Statistic:   {metrics['ks_statistic']:.4f}  (banking)")
    print(f"   F1 (default):   {metrics['f1']:.4f}")
    print(f"   Precision:      {metrics['precision']:.4f}")
    print(f"   Recall:         {metrics['recall']:.4f}")
    print(f"   Lift @ 10%:     {metrics['lift_at_10pct']:.2f}x")
    print(f"   Lift @ 20%:     {metrics['lift_at_20pct']:.2f}x")
    cm = metrics["confusion_matrix"]
    print(f"   Confusion: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")