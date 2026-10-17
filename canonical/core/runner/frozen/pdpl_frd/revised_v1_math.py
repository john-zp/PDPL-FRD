"""The one authorized Revised-v1 gate; no model, labels, data, or tuning.

The original mean-cosine implementation and original global-step capacity are
reused. Classifier scores only decide eligibility, never ranking or weighting.
"""
from numbers import Integral

import numpy as np

from .canonical_evaluation import probabilities
from .canonical_math import candidate_count, mine_candidates


QUANTILE_RULE = "observed_R_empirical_inverse_cdf_nearest_rank_0_95_ge_v1"


def _round(round_index):
    if isinstance(round_index, bool) or not isinstance(round_index, Integral) or not 1 <= round_index <= 4:
        raise ValueError("Revised v1 has exactly four joint rounds")
    return int(round_index)


def capacity(round_index, pool_size):
    """Same-global-step original t=2,3,4,5, not a new four-round ramp."""
    return candidate_count(_round(round_index) + 1, pool_size, total_epochs=5)


def _logits(value, name):
    value = np.asarray(value)
    if value.dtype != np.float32 or value.ndim != 1 or not len(value) or not np.isfinite(value).all():
        raise ValueError(name + " must be nonempty finite FP32 scalar logits")
    return value


def select_from_scores(real_logits, unlabeled_logits, U_row_indices, cosine_scores, round_index):
    """Deterministic eligibility/capacity over already frozen original scores.

    Arrays returned are independent copies. E and Q membership arrays are in
    original row order; selected_ranked_indices retain the cosine ranking.
    """
    j = _round(round_index)
    real_logits = _logits(real_logits, "R")
    unlabeled_logits = _logits(unlabeled_logits, "U")
    rows, scores = np.asarray(U_row_indices), np.asarray(cosine_scores)
    if (rows.ndim != 1 or len(rows) != len(unlabeled_logits) or rows.dtype.kind not in "iu"
            or np.any(rows < 0) or np.any(rows > np.iinfo(np.int64).max)
            or len(np.unique(rows)) != len(rows)):
        raise ValueError("U rows must be unique nonnegative int64-compatible indices")
    if scores.dtype != np.float32 or scores.shape != rows.shape or not np.isfinite(scores).all():
        raise ValueError("Original cosine scores must be aligned finite FP32 values")
    rows = rows.astype(np.int64, copy=False)
    rp, up = probabilities(real_logits), probabilities(unlabeled_logits)
    k = (19 * len(rp) + 19) // 20
    tau = float(np.sort(rp, kind="stable")[k - 1])
    eligible = up >= tau
    positions = np.flatnonzero(eligible)
    ranked = positions[np.lexsort((rows[positions], -scores[positions]))]
    maximum = capacity(j, len(rows))
    selected = rows[ranked[:min(maximum, len(positions))]].copy()
    below, equal, above = (int(np.count_nonzero(rp < tau)), int(np.count_nonzero(rp == tau)),
                           int(np.count_nonzero(rp > tau)))
    return {
        "round_index": j, "original_epoch": j + 1, "source_optimizer_steps": 200 * j,
        "quantile_rule": QUANTILE_RULE, "alpha_gate": 0.05, "quantile_rank": k, "tau": tau,
        "R_probabilities": rp.copy(), "U_probabilities": up.copy(),
        "R_below": below, "R_equal": equal, "R_above": above,
        "R_acceptance_rate": (equal + above) / len(rp),
        "eligible_mask": eligible.copy(), "eligible_indices": np.sort(rows[eligible]).copy(),
        "eligible_count": len(positions), "capacity": maximum,
        "selected_ranked_indices": selected, "selected_sorted_indices": np.sort(selected).copy(),
        "selected_count": len(selected), "cosine_scores": scores.copy(),
        "capacity_fill_rate": len(selected) / maximum if maximum else None,
    }


def select_capacity_gate(real_logits, unlabeled_logits, U_row_indices, fake_U, fake_reference, round_index):
    """Recompute exactly the original cosine; replace only quota acceptance."""
    j = _round(round_index)
    _, scores = mine_candidates(fake_U, fake_reference, U_row_indices, epoch=j + 1, total_epochs=5)
    return select_from_scores(real_logits, unlabeled_logits, U_row_indices, scores, j)
