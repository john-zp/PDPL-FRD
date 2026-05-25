from typing import Optional, Tuple

import torch
import torch.nn.functional as F


@torch.no_grad()
def build_fake_nullspace_projector(
    fake_features: torch.Tensor,
    hidden_dim: int,
    threshold: float = 3.0,
    max_features: int = 4096,
    eps: float = 1e-12,
) -> Tuple[Optional[torch.Tensor], dict]:
    """
    Build P_perp = U2 U2^T where U2 spans the null/low-fake subspace.

    fake_features: [num_fake, hidden_dim]
    Returns a CPU tensor projector [hidden_dim, hidden_dim] and diagnostics.
    """
    if fake_features is None or fake_features.numel() == 0 or fake_features.shape[0] < 2:
        return None, {"rank": 0, "num_fake_features": 0, "reason": "not_enough_fake_features"}

    feats = fake_features.detach().float()
    if feats.shape[0] > max_features:
        idx = torch.randperm(feats.shape[0], device=feats.device)[:max_features]
        feats = feats[idx]
    feats = F.normalize(feats, p=2, dim=-1)

    try:
        # SVD on F^T, consistent with Disco.
        U, S, _ = torch.linalg.svd(feats.t(), full_matrices=True)
    except RuntimeError:
        U, S, _ = torch.linalg.svd(feats.cpu().t(), full_matrices=True)
        U, S = U.to(feats.device), S.to(feats.device)

    rank = int((S > threshold).sum().item())
    rank = min(rank, U.shape[1] - 1) if U.shape[1] > 1 else 0
    credible_basis = U[:, rank:]
    if credible_basis.numel() == 0:
        P = torch.eye(hidden_dim, device=feats.device)
    else:
        P = credible_basis @ credible_basis.t()
    info = {
        "rank": rank,
        "num_fake_features": int(feats.shape[0]),
        "top_singular_value": float(S[0].item()) if S.numel() else 0.0,
        "threshold": float(threshold),
    }
    return P.detach().cpu(), info
