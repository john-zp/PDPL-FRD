"""Paper-Spec math, separate from the frozen legacy implementation.

These functions have no model/data loading, hidden-label access or random draws.
The runner owns previous-Q membership, feature extraction and classifier parameters.
"""
from numbers import Integral
from typing import Iterable, Tuple

import numpy as np
import torch
import torch.nn.functional as F


PAPER_EPS = 1e-12


def candidate_count(epoch: int, pool_size: int, total_epochs: int = 5) -> int:
    """Exact floor(t * 0.3 * |U| / T), for one-based paper epochs."""
    for name, value in (("epoch", epoch), ("pool_size", pool_size), ("total_epochs", total_epochs)):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError(f"{name} must be an integer.")
    if total_epochs < 1 or not 1 <= epoch <= total_epochs or pool_size < 0:
        raise ValueError("Require total_epochs >= 1, 1 <= epoch <= total_epochs, and pool_size >= 0.")
    return (3 * int(epoch) * int(pool_size)) // (10 * int(total_epochs))


def _features(value: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or value.shape[1] == 0:
        raise ValueError(f"{name} must be a [rows, positive feature dimension] tensor.")
    if value.dtype not in (torch.float32, torch.float64):
        raise ValueError(f"{name} must use float32 or float64; mixed precision is not implicit.")
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"Non-finite {name}.")
    return F.normalize(value.detach(), p=2, dim=1, eps=PAPER_EPS)


@torch.no_grad()
def mine_candidates(
    fake_U: torch.Tensor,
    fake_reference: torch.Tensor,
    U_row_indices,
    epoch: int,
    total_epochs: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return selected row IDs in ranking order and all scores in input-U order.

    ``fake_reference`` must come from K union Q_previous. The mean normalized
    reference is NOT normalized again: U @ mean(reference) is mean cosine,
    without materializing a |U| by |reference| similarity matrix.
    """
    unlabeled = _features(fake_U, "fake_U")
    reference = _features(fake_reference, "fake_reference")
    if reference.shape[0] == 0:
        raise ValueError("Paper mining requires a nonempty K union Q_previous reference.")
    if (unlabeled.shape[1] != reference.shape[1] or unlabeled.dtype != reference.dtype
            or unlabeled.device != reference.device):
        raise ValueError("Unlabeled and reference features must share dimension, dtype and device.")
    rows = np.asarray(U_row_indices)
    if (rows.ndim != 1 or len(rows) != len(unlabeled)
            or rows.dtype.kind not in "iu" or np.any(rows < 0)
            or np.any(rows > np.iinfo(np.int64).max)
            or len(np.unique(rows)) != len(rows)):
        raise ValueError("U_row_indices must contain unique, nonnegative int64-compatible row indices.")
    rows = rows.astype(np.int64, copy=False)
    count = candidate_count(epoch, len(rows), total_epochs)
    scores = (unlabeled @ reference.mean(dim=0)).detach().cpu().numpy()
    if not np.isfinite(scores).all():
        raise FloatingPointError("Non-finite mean-cosine mining scores.")
    # lexsort's last key is primary: descending score, then original row order.
    ranked_positions = np.lexsort((rows, -scores))
    return rows[ranked_positions[:count]].copy(), scores.copy()


@torch.no_grad()
def build_paper_projector(fake_features: torch.Tensor, threshold: float = 3.0):
    """Full-F SVD projector, retaining every left direction with sigma <= xi.

    For F.T shaped [d,n], reduced SVD already supplies all d left vectors when
    n >= d. When n < d, full SVD supplies the missing nullspace while its right
    matrix remains only n by n. No truncation, random subsampling or rank cap.
    Output stays on the input device and uses the input floating dtype.
    """
    if isinstance(threshold, bool) or not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and nonnegative.")
    features = _features(fake_features, "fake_features")
    n_rows, dimension = features.shape
    if n_rows:
        left, singular_values, _ = torch.linalg.svd(features.T, full_matrices=n_rows < dimension)
        if not torch.isfinite(left).all() or not torch.isfinite(singular_values).all():
            raise FloatingPointError("Non-finite paper SVD output.")
        rank = int((singular_values > threshold).sum().item())
        complement = left[:, rank:]
        projector = complement @ complement.T
    else:
        singular_values = features.new_empty((0,))
        rank = 0
        projector = torch.eye(dimension, device=features.device, dtype=features.dtype)
    if not torch.isfinite(projector).all():
        raise FloatingPointError("Non-finite paper projector.")
    info = {
        "rank": rank,
        "retained_dimension": dimension - rank,
        "num_fake_features": n_rows,
        "feature_dimension": dimension,
        "threshold": float(threshold),
        "singular_values": singular_values.detach().cpu().tolist(),
        "top_singular_value": float(singular_values[0].item()) if n_rows else 0.0,
        "feature_subsampling": False,
        "svd_full_matrices": n_rows < dimension if n_rows else None,
    }
    return projector.detach(), info


def paper_calibration(
    winner_scores: torch.Tensor,
    loser_scores: torch.Tensor,
    beta: float,
    params: Iterable[torch.nn.Parameter],
):
    """Instantaneous Eq. (23)-(25), with classifier-head mean-score gradients.

    Alpha and its inverse are detached. No EMA, clamp, gradient-norm floor or
    fallback is applied; an undefined/non-finite calibration stops the run.
    autograd.grad leaves parameter .grad buffers untouched and retains the
    score graph for the caller's final backward pass.
    """
    if (winner_scores.ndim != 1 or winner_scores.shape != loser_scores.shape
            or winner_scores.numel() == 0 or winner_scores.dtype != loser_scores.dtype
            or winner_scores.device != loser_scores.device
            or winner_scores.dtype not in (torch.float32, torch.float64)):
        raise ValueError("Winner/loser scores must be matching nonempty floating vectors.")
    if not np.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive.")
    parameters = [parameter for parameter in params if parameter.requires_grad]
    if (not parameters or not torch.is_grad_enabled()
            or not winner_scores.requires_grad or not loser_scores.requires_grad):
        raise ValueError("Paper RC requires an active graph and trainable classifier parameters.")
    if not torch.isfinite(winner_scores).all() or not torch.isfinite(loser_scores).all():
        raise FloatingPointError("Non-finite scores supplied to paper RC.")
    margin = float(beta) * (winner_scores.detach() - loser_scores.detach())
    if not torch.isfinite(margin).all():
        raise FloatingPointError("Non-finite preference margin in paper RC.")
    # Mean magnitudes of per-pair DPO incentives; both are symmetric here.
    d_w = (float(beta) * torch.sigmoid(-margin)).mean()
    d_l = d_w.clone()
    winner_gradients = torch.autograd.grad(
        winner_scores.mean(), parameters, retain_graph=True, create_graph=False, allow_unused=True,
    )
    loser_gradients = torch.autograd.grad(
        loser_scores.mean(), parameters, retain_graph=True, create_graph=False, allow_unused=True,
    )

    def gradient_norm(gradients):
        total = winner_scores.new_zeros(())
        for gradient in gradients:
            if gradient is not None:
                total = total + gradient.detach().to(dtype=total.dtype).square().sum()
        return total.sqrt()

    sw, sl = gradient_norm(winner_gradients), gradient_norm(loser_gradients)
    ratio = d_w / (d_l + PAPER_EPS)
    target_ratio = sl / (sw + PAPER_EPS)
    alpha = (target_ratio / (ratio + PAPER_EPS)).sqrt().detach()
    alpha_inverse = alpha.reciprocal().detach()
    values = (d_w, d_l, sw, sl, ratio, target_ratio, alpha, alpha_inverse)
    if not all(bool(torch.isfinite(value).item()) for value in values):
        raise FloatingPointError("Undefined/non-finite instantaneous paper calibration; no clamp or fallback.")
    winner_rc = alpha * winner_scores + (1.0 - alpha) * winner_scores.detach()
    loser_rc = alpha_inverse * loser_scores + (1.0 - alpha_inverse) * loser_scores.detach()
    if not torch.isfinite(winner_rc).all() or not torch.isfinite(loser_rc).all():
        raise FloatingPointError("Non-finite calibrated paper scores.")
    stats = {
        "d_w": float(d_w.item()), "d_l": float(d_l.item()),
        "sw_norm": float(sw.item()), "sl_norm": float(sl.item()),
        "r": float(ratio.item()), "r_star": float(target_ratio.item()),
        "alpha": float(alpha.item()), "alpha_inverse": float(alpha_inverse.item()),
        "epsilon": PAPER_EPS, "calibrated": True,
        "gradient_norm_parameters": "classifier_head", "ema": False, "alpha_clipping": False,
    }
    return winner_rc, loser_rc, stats
