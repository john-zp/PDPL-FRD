from typing import Tuple

import numpy as np


def _confusion_counts(y_true, y_pred) -> Tuple[int, int, int, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def real_review_preservation_rate(y_true, y_pred) -> float:
    _, tn, fp, _ = _confusion_counts(y_true, y_pred)
    den = tn + fp
    return float(tn / den) if den else float("nan")


def false_positive_rate_real(y_true, y_pred) -> float:
    _, tn, fp, _ = _confusion_counts(y_true, y_pred)
    den = tn + fp
    return float(fp / den) if den else float("nan")


def _top_fraction_count(n: int, fraction: float) -> int:
    if n <= 0:
        return 0
    return max(1, int(np.ceil(float(fraction) * n)))


def topk_fake_capture_rate(y_true, y_score, fraction: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    total_fake = int(np.sum(y_true == 1))
    if total_fake == 0 or len(y_true) == 0:
        return float("nan")
    k = _top_fraction_count(len(y_true), fraction)
    top_idx = np.argsort(-y_score)[:k]
    return float(np.sum(y_true[top_idx] == 1) / total_fake)


def audit_precision_at_fraction(y_true, y_score, fraction: float) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    if len(y_true) == 0:
        return float("nan")
    k = _top_fraction_count(len(y_true), fraction)
    top_idx = np.argsort(-y_score)[:k]
    return float(np.sum(y_true[top_idx] == 1) / k)


def workload_reduction(y_true, y_score, target_fake_fraction: float = 0.8) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score).astype(float)
    n = len(y_true)
    total_fake = int(np.sum(y_true == 1))
    if n == 0 or total_fake == 0:
        return float("nan")

    target_fake = max(1, int(np.ceil(float(target_fake_fraction) * total_fake)))
    order = np.argsort(-y_score)
    cumulative_fake = np.cumsum(y_true[order] == 1)
    hit = np.where(cumulative_fake >= target_fake)[0]
    if len(hit) == 0:
        model_audits = n
    else:
        model_audits = int(hit[0] + 1)

    random_audits = max(1.0, float(target_fake_fraction) * n)
    return float((random_audits - model_audits) / random_audits)


def expected_moderation_utility(
    y_true,
    y_pred,
    benefit_tp: float = 5.0,
    cost_fp: float = 2.0,
    cost_fn: float = 4.0,
    cost_audit: float = 0.1,
    number_audited: int = None,
) -> float:
    tp, _, fp, fn = _confusion_counts(y_true, y_pred)
    if number_audited is None:
        number_audited = int(np.sum(np.asarray(y_pred).astype(int) == 1))
    utility = benefit_tp * tp - cost_fp * fp - cost_fn * fn - cost_audit * int(number_audited)
    return float(utility)


def best_cost_sensitive_threshold(
    y_true,
    y_score,
    benefit_tp: float = 5.0,
    cost_fp: float = 2.0,
    cost_fn: float = 4.0,
    cost_audit: float = 0.1,
) -> Tuple[float, float]:
    y_score = np.asarray(y_score).astype(float)
    if len(y_score) == 0:
        return float("nan"), float("nan")
    thresholds = np.unique(np.concatenate(([0.0, 0.5, 1.0], y_score)))
    best_thr = 0.5
    best_utility = -float("inf")
    for thr in thresholds:
        pred = (y_score >= thr).astype(int)
        utility = expected_moderation_utility(
            y_true,
            pred,
            benefit_tp=benefit_tp,
            cost_fp=cost_fp,
            cost_fn=cost_fn,
            cost_audit=cost_audit,
            number_audited=int(np.sum(pred == 1)),
        )
        if utility > best_utility:
            best_utility = utility
            best_thr = float(thr)
    return best_thr, float(best_utility)
