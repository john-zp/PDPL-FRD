from typing import Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .decision_support import (
    audit_precision_at_fraction,
    best_cost_sensitive_threshold,
    expected_moderation_utility,
    false_positive_rate_real,
    real_review_preservation_rate,
    topk_fake_capture_rate,
    workload_reduction,
)


RESULT_METRIC_COLUMNS = [
    "accuracy",
    "precision",
    "recall",
    "macro_f1",
    "fake_f1",
    "roc_auc",
    "pr_auc",
    "real_preservation_rate",
    "false_positive_rate_real",
    "top5_fake_capture",
    "top10_fake_capture",
    "top20_fake_capture",
    "audit_precision_5",
    "audit_precision_10",
    "audit_precision_20",
    "workload_reduction",
    "expected_utility",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(float), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def _as_score(y_score_or_logits, from_logits: bool = True) -> np.ndarray:
    arr = np.asarray(y_score_or_logits).astype(float)
    if from_logits:
        return _sigmoid(arr)
    return np.clip(arr, 0.0, 1.0)


def compute_metrics_from_scores(
    y_true,
    y_score,
    y_pred: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    benefit_tp: float = 5.0,
    cost_fp: float = 2.0,
    cost_fn: float = 4.0,
    cost_audit: float = 0.1,
    workload_target_fake_fraction: float = 0.8,
) -> Dict[str, float]:
    """Compute classification and moderation metrics from fake-risk scores."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if y_pred is None:
        y_pred = (y_score >= threshold).astype(int)
    else:
        y_pred = np.asarray(y_pred).astype(int)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "fake_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "real_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "fake_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fake_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "real_precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "real_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "real_preservation_rate": real_review_preservation_rate(y_true, y_pred),
        "false_positive_rate_real": false_positive_rate_real(y_true, y_pred),
        "top5_fake_capture": topk_fake_capture_rate(y_true, y_score, 0.05),
        "top10_fake_capture": topk_fake_capture_rate(y_true, y_score, 0.10),
        "top20_fake_capture": topk_fake_capture_rate(y_true, y_score, 0.20),
        "audit_precision_5": audit_precision_at_fraction(y_true, y_score, 0.05),
        "audit_precision_10": audit_precision_at_fraction(y_true, y_score, 0.10),
        "audit_precision_20": audit_precision_at_fraction(y_true, y_score, 0.20),
        "workload_reduction": workload_reduction(y_true, y_score, target_fake_fraction=workload_target_fake_fraction),
        "expected_utility": expected_moderation_utility(
            y_true,
            y_pred,
            benefit_tp=benefit_tp,
            cost_fp=cost_fp,
            cost_fn=cost_fn,
            cost_audit=cost_audit,
            number_audited=int(np.sum(y_pred == 1)),
        ),
    }

    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = float(roc_auc_score(y_true, y_score))
        out["pr_auc"] = float(average_precision_score(y_true, y_score))
    else:
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")

    best_thr, best_util = best_cost_sensitive_threshold(
        y_true,
        y_score,
        benefit_tp=benefit_tp,
        cost_fp=cost_fp,
        cost_fn=cost_fn,
        cost_audit=cost_audit,
    )
    out["best_cost_sensitive_threshold"] = best_thr
    out["best_expected_utility"] = best_util

    # Backward-compatible aliases used by the initial implementation.
    out["pr_auc_fake"] = out["pr_auc"]
    return out


def compute_binary_metrics(y_true, logits, threshold: float = 0.5) -> Dict[str, float]:
    """Backward-compatible metric entry point for model logits."""
    probs_fake = _as_score(logits, from_logits=True)
    return compute_metrics_from_scores(y_true, probs_fake, threshold=threshold)


def metrics_for_result_row(metrics: Dict[str, float]) -> Dict[str, float]:
    return {k: metrics.get(k, float("nan")) for k in RESULT_METRIC_COLUMNS}
