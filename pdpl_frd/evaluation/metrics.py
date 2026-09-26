"""Evaluation of existing continuous scores under already-bound thresholds.

Test evaluation never selects a threshold. AP is one ranking statistic for the
score vector; there is no threshold-specific AP.
"""
import math
import numpy as np
from sklearn.metrics import average_precision_score
from pdpl_frd.canonical_evaluation import operating_metrics


def threshold_from_binding(binding):
    value = float.fromhex(binding['validation_selected_threshold_hex'])
    if not math.isfinite(value) or value < 0 or value > np.nextafter(1.0, np.inf):
        raise ValueError('FROZEN_THRESHOLD_INVALID')
    if binding.get('selection_split') != 'validation':
        raise ValueError('THRESHOLD_MUST_HAVE_VALIDATION_PROVENANCE')
    return value


def evaluate_scores(labels, scores, binding):
    """No threshold search, calibration, retraining, or checkpoint selection."""
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels)
    if scores.ndim != 1 or not len(scores) or labels.shape != scores.shape:
        raise ValueError('ALIGNED_NONEMPTY_SCORES_AND_LABELS_REQUIRED')
    if set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('BINARY_LABELS_AND_FINITE_PROBABILITIES_REQUIRED')
    threshold = threshold_from_binding(binding)
    return {'ap': float(average_precision_score(labels, scores)),
            'ap_definition': 'sklearn.average_precision_score',
            'operating_points': {'fixed_0_5': operating_metrics(labels, scores, 0.5),
                                 'validation_selected': operating_metrics(labels, scores, threshold)},
            'threshold_selection_performed': False}


def shared_zero_shot_identity(dataset, *, seed=None):
    if seed is not None:
        raise ValueError('M4_HAS_ONE_SHARED_PREDICTOR_NOT_SEED_REPLICATES')
    if dataset not in ('amazon_cg_or', 'bfrd_bengali'):
        raise ValueError('DATASET_OUTSIDE_REPORTED_SCOPE')
    return {'dataset': dataset, 'method': 'M4', 'seed': None,
            'result_instance': 'SHARED ZERO-SHOT PREDICTION', 'seed_standard_deviation': None}
