from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F


class RewardCalibrator:
    """
    DB/RC-style backward-only calibration for pairwise fake-review preference learning.

    Winner score is credibility of real reviews; loser score is credibility of fake reviews.
    For DPO-style loss, analytic incentives are symmetric, but the class keeps the interface
    extensible for asymmetric objectives.
    """

    def __init__(self, ema_beta: float = 0.98, eps: float = 1e-12, max_alpha: float = 10.0):
        self.ema_beta = float(ema_beta)
        self.eps = float(eps)
        self.max_alpha = float(max_alpha)
        self.ema_log_dw = None
        self.ema_log_dl = None
        self.ema_log_sw = None
        self.ema_log_sl = None
        self.last_stats = {}

    def _update_ema(self, name: str, value: torch.Tensor) -> torch.Tensor:
        old = getattr(self, name)
        if old is None:
            new = value.detach()
        else:
            new = self.ema_beta * old + (1.0 - self.ema_beta) * value.detach()
        setattr(self, name, new)
        return new

    def __call__(
        self,
        winner_scores: torch.Tensor,
        loser_scores: torch.Tensor,
        beta: float,
        params: Iterable[torch.nn.Parameter],
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
        params = [p for p in params if p.requires_grad]
        if len(params) == 0 or not torch.is_grad_enabled():
            return winner_scores, loser_scores, {"alpha": 1.0, "calibrated": False}

        margin = winner_scores - loser_scores
        # DPO incentives: d_w = d_l = beta * sigmoid(-beta * margin)
        inc = float(beta) * torch.sigmoid(-float(beta) * margin.detach())
        dw = inc.mean().clamp(min=self.eps)
        dl = inc.mean().clamp(min=self.eps)
        log_dw = self._update_ema("ema_log_dw", torch.log(dw))
        log_dl = self._update_ema("ema_log_dl", torch.log(dl))
        log_r = log_dw - log_dl

        zw = winner_scores.float().mean()
        zl = loser_scores.float().mean()
        gw = torch.autograd.grad(zw, params, retain_graph=True, create_graph=False, allow_unused=True)
        gl = torch.autograd.grad(zl, params, retain_graph=True, create_graph=False, allow_unused=True)
        sw_sq = torch.zeros((), device=winner_scores.device)
        sl_sq = torch.zeros((), device=winner_scores.device)
        dot = torch.zeros((), device=winner_scores.device)
        for gwi, gli in zip(gw, gl):
            if gwi is not None:
                sw_sq = sw_sq + gwi.detach().float().pow(2).sum()
            if gli is not None:
                sl_sq = sl_sq + gli.detach().float().pow(2).sum()
            if gwi is not None and gli is not None:
                dot = dot + (gwi.detach().float() * gli.detach().float()).sum()
        sw = torch.sqrt(sw_sq.clamp(min=self.eps))
        sl = torch.sqrt(sl_sq.clamp(min=self.eps))
        log_sw = self._update_ema("ema_log_sw", torch.log(sw))
        log_sl = self._update_ema("ema_log_sl", torch.log(sl))
        log_r_star = log_sl - log_sw

        log_delta = (log_r_star - log_r).detach()
        alpha = torch.exp(0.5 * log_delta).clamp(min=1.0 / self.max_alpha, max=self.max_alpha).detach()
        alpha_inv = (1.0 / alpha).detach()

        winner_rc = alpha * winner_scores + (1.0 - alpha) * winner_scores.detach()
        loser_rc = alpha_inv * loser_scores + (1.0 - alpha_inv) * loser_scores.detach()

        rho = dot / (sw * sl).clamp(min=self.eps)
        self.last_stats = {
            "alpha": float(alpha.item()),
            "log_r": float(log_r.item()),
            "log_r_star": float(log_r_star.item()),
            "sw_norm": float(sw.item()),
            "sl_norm": float(sl.item()),
            "rho": float(rho.item()),
            "calibrated": True,
        }
        return winner_rc, loser_rc, self.last_stats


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
