from typing import Dict, Iterable, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from .utils import move_batch_to_device


class ProgressiveFakeMiner:
    """Progressively expands fake candidates using fake-aware representation similarity."""

    def __init__(
        self,
        known_fake_indices: Iterable[int],
        unlabeled_indices: Iterable[int],
        gamma: float = 0.3,
        warmup_epochs: int = 1,
        epochs_to_max: int = 5,
    ):
        self.known_fake_indices: Set[int] = set(int(i) for i in known_fake_indices)
        self.unlabeled_indices: Set[int] = set(int(i) for i in unlabeled_indices)
        self.gamma = float(gamma)
        self.warmup_epochs = int(warmup_epochs)
        self.epochs_to_max = max(1, int(epochs_to_max))
        self.pseudo_fake_indices: Set[int] = set()
        self.fake_degree: Dict[int, float] = {}

    def current_ratio(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return 0.0
        progress = min(1.0, float(epoch - self.warmup_epochs + 1) / float(self.epochs_to_max))
        return self.gamma * progress

    @torch.no_grad()
    def collect_fake_features(self, model, dataset, device, batch_size: int, indices: Iterable[int]) -> torch.Tensor:
        idx_list = list(int(i) for i in indices)
        if len(idx_list) == 0:
            return torch.empty(0, model.classifier[-1].in_features if hasattr(model.classifier[-1], "in_features") else 0)
        feats = []
        model.eval()
        for start in range(0, len(idx_list), batch_size):
            batch_idx = np.asarray(idx_list[start : start + batch_size])
            batch = move_batch_to_device(dataset.get_batch(batch_idx), device)
            out = model(batch, projector=None)
            feats.append(out["fake_h"].detach().cpu())
        return torch.cat(feats, dim=0) if feats else torch.empty(0)

    @torch.no_grad()
    def update(self, model, dataset, device, epoch: int, batch_size: int = 128) -> Dict:
        ratio = self.current_ratio(epoch)
        if ratio <= 0 or len(self.unlabeled_indices) == 0 or len(self.known_fake_indices) == 0:
            return {
                "pseudo_fake_count": len(self.pseudo_fake_indices),
                "selected_this_epoch": 0,
                "mining_ratio": ratio,
                "reason": "warmup_or_no_candidates",
            }

        known_idx = sorted(self.known_fake_indices | self.pseudo_fake_indices)
        unlabeled_idx = sorted(self.unlabeled_indices)
        known_feats = self.collect_fake_features(model, dataset, device, batch_size, known_idx)
        if known_feats.shape[0] == 0:
            return {"pseudo_fake_count": len(self.pseudo_fake_indices), "selected_this_epoch": 0, "mining_ratio": ratio, "reason": "no_known_feats"}
        known_feats = F.normalize(known_feats, p=2, dim=-1).to(device)

        scores = []
        model.eval()
        for start in range(0, len(unlabeled_idx), batch_size):
            batch_idx = np.asarray(unlabeled_idx[start : start + batch_size])
            batch = move_batch_to_device(dataset.get_batch(batch_idx), device)
            out = model(batch, projector=None)
            cand = F.normalize(out["fake_h"], p=2, dim=-1)
            sim = cand @ known_feats.t()
            degree = sim.mean(dim=1).detach().cpu().numpy()
            for idx, val in zip(batch_idx.tolist(), degree.tolist()):
                scores.append((idx, float(val)))
                self.fake_degree[int(idx)] = float(val)

        num_select = int(round(len(unlabeled_idx) * ratio))
        if num_select <= 0:
            return {"pseudo_fake_count": len(self.pseudo_fake_indices), "selected_this_epoch": 0, "mining_ratio": ratio, "reason": "zero_selection"}
        scores.sort(key=lambda x: x[1], reverse=True)
        selected = {int(i) for i, _ in scores[:num_select]}
        before = len(self.pseudo_fake_indices)
        self.pseudo_fake_indices = selected
        selected_this_epoch = max(0, len(self.pseudo_fake_indices) - before)
        return {
            "pseudo_fake_count": len(self.pseudo_fake_indices),
            "selected_this_epoch": selected_this_epoch,
            "mining_ratio": ratio,
            "max_fake_degree": float(scores[0][1]) if scores else 0.0,
            "min_selected_fake_degree": float(scores[num_select - 1][1]) if scores and num_select <= len(scores) else 0.0,
        }

    def all_fake_indices_for_training(self):
        return np.asarray(sorted(self.known_fake_indices | self.pseudo_fake_indices), dtype=np.int64)
