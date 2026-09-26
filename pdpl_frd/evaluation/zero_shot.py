"""Direct probability-domain M4 evaluation: one shared predictor per dataset.
No training-seed replication, no sigmoid conversion, no score calibration.
"""
from decimal import Decimal
import numpy as np
from sklearn.metrics import average_precision_score
from pdpl_frd.canonical_evaluation import exact_macro, operating_metrics
RULE = 'validation_macro_f1_exact_breakpoints_v1'
SHARED_ZERO_SHOT = 'SHARED ZERO-SHOT PREDICTION'

def score_domain_analysis(labels, scores):
    """Frozen exact-breakpoint rule applied directly to probability scores.

    This intentionally has no sigmoid, clipping, calibration, or logit conversion.
    The candidate above max(score) is retained even when max(score) equals one.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=np.float64)
    if (scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1)) or labels.shape != scores.shape
            or set(labels.tolist()) != {0, 1}):
        raise ValueError('Require aligned finite probability scores and both binary classes')
    candidates = np.unique(np.r_[0., .5, scores, np.nextafter(scores.max(), np.inf)])
    order = np.argsort(scores, kind='stable')
    sorted_scores, sorted_y = scores[order], labels[order]
    prefix = np.r_[0, np.cumsum(sorted_y)]
    below = np.searchsorted(sorted_scores, candidates, side='left')
    positives = int(labels.sum())
    best_value, best_threshold = None, None
    for threshold, n_below in zip(candidates, below):
        fn = int(prefix[n_below]); tn = int(n_below) - fn
        value = exact_macro({'tp': positives - fn, 'fp': len(labels) - positives - tn,
                             'fn': fn, 'tn': tn})
        candidate = float(threshold)
        if (best_value is None or value > best_value or
                (value == best_value and (abs(candidate - .5), candidate) <
                 (abs(best_threshold - .5), best_threshold))):
            best_value, best_threshold = value, candidate
    return {'rule_id': RULE, 'selection_split': 'validation',
            'prediction_rule': 'p_fake >= threshold', 'candidate_count': len(candidates),
            'candidates': candidates.tolist(), 'selected_threshold': best_threshold,
            'validation_max_macro_f1': float(best_value), 'max_macro_fraction': str(best_value),
            'tie_break': ['nearest_threshold_to_0.5', 'smaller_threshold'],
            'ap': float(average_precision_score(labels, scores)),
            'operating_points': {'fixed_0_5': operating_metrics(labels, scores, .5),
                                 'validation_macro_f1': operating_metrics(labels, scores, best_threshold)}}

def _zero_shot_probability(blob):
    from pdpl_frd.auxiliary.cue_cache import _json
    obj = _json(blob, decimal_numbers=True)
    if not isinstance(obj, dict) or set(obj) != {'fake_review_probability'}:
        raise ValueError('Zero-shot schema changed')
    value = obj['fake_review_probability']
    if type(value) is not Decimal or not value.is_finite() or not Decimal(0) <= value <= Decimal(1):
        raise ValueError('Zero-shot probability is not a finite JSON number in [0,1]')
    return float(value)
