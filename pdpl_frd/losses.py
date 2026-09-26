"""Unchanged objectives; the Legacy EMA RewardCalibrator is not exported."""
from typing import Optional
import torch
import torch.nn.functional as F

def preference_dpo_loss(winner_scores: torch.Tensor, loser_scores: torch.Tensor, beta: float = 1.0, weights: Optional[torch.Tensor] = None):
    logits = float(beta) * (winner_scores - loser_scores)
    losses = -F.logsigmoid(logits)
    if weights is not None:
        losses = losses * weights.to(losses.device).float()
    return losses.mean()


def supervised_ce_loss(fake_logits: torch.Tensor, labels: torch.Tensor):
    # labels: 0 real, 1 fake, -1 unknown. Unknown samples ignored.
    mask = labels >= 0
    if mask.sum() == 0:
        return torch.zeros((), device=fake_logits.device)
    return F.binary_cross_entropy_with_logits(fake_logits[mask], labels[mask].float())


def disentanglement_loss(semantic_h: torch.Tensor, fake_h: torch.Tensor) -> torch.Tensor:
    # Encourage semantic and fake-aware subspaces not to collapse into the same directions.
    cos = F.cosine_similarity(semantic_h, fake_h, dim=-1)
    return torch.mean(cos.pow(2))
