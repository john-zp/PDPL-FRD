"""Registered validation-only operating points. No test loader or optimizer."""
from fractions import Fraction

import numpy as np
from sklearn.metrics import average_precision_score


def probabilities(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or not len(logits) or not np.isfinite(logits).all():
        raise ValueError("Require nonempty finite scalar logits")
    return np.exp(-np.logaddexp(0.0, -logits))


def confusion(labels, scores, threshold):
    labels, scores = np.asarray(labels), np.asarray(scores)
    pred = scores >= threshold
    return {"tp": int(((labels == 1) & pred).sum()), "fp": int(((labels == 0) & pred).sum()),
            "fn": int(((labels == 1) & ~pred).sum()), "tn": int(((labels == 0) & ~pred).sum())}


def exact_macro(counts):
    tp, fp, fn, tn = (counts[k] for k in ("tp", "fp", "fn", "tn"))
    a, b = 2 * tp + fp + fn, 2 * tn + fp + fn
    return (Fraction(tp, a) if a else Fraction(0)) + (Fraction(tn, b) if b else Fraction(0))


def operating_metrics(labels, scores, threshold):
    c = confusion(labels, scores, threshold)
    denominator = 2 * c["tp"] + c["fp"] + c["fn"]
    real_total = c["tn"] + c["fp"]
    return {"threshold": float(threshold), "macro_f1": float(exact_macro(c)),
            "fake_f1": 2 * c["tp"] / denominator if denominator else 0.0,
            "rrpr": c["tn"] / real_total if real_total else None, "confusion_matrix": c}


def validation_analysis(labels, logits):
    labels = np.asarray(labels)
    scores = probabilities(logits)
    if labels.shape != scores.shape or set(labels.tolist()) != {0, 1}:
        raise ValueError("Mandatory validation threshold requires both binary classes")
    candidates = np.unique(np.r_[0.0, 0.5, scores, np.nextafter(scores.max(), np.inf)])
    order = np.argsort(scores, kind="stable")
    sorted_scores, sorted_y = scores[order], labels[order]
    prefix = np.r_[0, np.cumsum(sorted_y)]
    below = np.searchsorted(sorted_scores, candidates, side="left")
    positive = int(labels.sum())
    best_value, best_threshold = None, None
    for threshold, n_below in zip(candidates, below):
        fn = int(prefix[n_below]); tn = int(n_below) - fn
        counts = {"tp": positive - fn, "fp": len(labels) - positive - tn, "fn": fn, "tn": tn}
        value = exact_macro(counts)
        if (best_value is None or value > best_value or
                (value == best_value and (abs(float(threshold) - .5), float(threshold)) <
                 (abs(best_threshold - .5), best_threshold))):
            best_value, best_threshold = value, float(threshold)
    return {"rule_id": "validation_macro_f1_exact_breakpoints_v1", "selection_split": "validation",
            "prediction_rule": "p_fake >= threshold", "candidate_count": len(candidates),
            "candidates": candidates.tolist(), "selected_threshold": best_threshold,
            "validation_max_macro_f1": float(best_value), "max_macro_fraction": str(best_value),
            "tie_break": ["nearest_threshold_to_0.5", "smaller_threshold"],
            "ap": float(average_precision_score(labels, scores)),
            "operating_points": {"fixed_0_5": operating_metrics(labels, scores, .5),
                                 "validation_macro_f1": operating_metrics(labels, scores, best_threshold)}}
