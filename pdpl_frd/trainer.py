import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from .losses import RewardCalibrator, disentanglement_loss, preference_dpo_loss, supervised_ce_loss
from .metrics import compute_binary_metrics
from .miner import ProgressiveFakeMiner
from .projector import build_fake_nullspace_projector
from .utils import append_jsonl, ensure_dir, move_batch_to_device, save_json


@dataclass
class TrainConfig:
    output_dir: str = "outputs/pdpl_frd"
    epochs: int = 10
    steps_per_epoch: int = 200
    batch_size: int = 32
    eval_batch_size: int = 64
    lr: float = 2e-5
    weight_decay: float = 0.01
    beta: float = 1.0
    lambda_ce: float = 1.0
    lambda_pref: float = 1.0
    lambda_dis: float = 0.05
    use_llm_features: bool = True
    use_disentanglement: bool = True
    use_projection: bool = True
    use_progressive_mining: bool = True
    use_reward_calibration: bool = True
    use_preference_loss: bool = True
    projector_threshold: float = 3.0
    projector_max_features: int = 4096
    projection_residual: float = 0.5
    gamma: float = 0.3
    mining_warmup_epochs: int = 1
    mining_epochs_to_max: int = 5
    rc_ema_beta: float = 0.98
    max_grad_norm: float = 1.0
    early_stop_patience: int = 5
    metric_for_best: str = "macro_f1"
    save_checkpoints: bool = True


class PDPLTrainer:
    def __init__(self, model, train_dataset, valid_dataset, config: TrainConfig, device: torch.device):
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.valid_dataset = valid_dataset
        self.cfg = config
        self.device = device
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.calibrator = RewardCalibrator(ema_beta=config.rc_ema_beta) if config.use_reward_calibration else None
        self.miner = ProgressiveFakeMiner(
            known_fake_indices=train_dataset.known_fake_indices(),
            unlabeled_indices=train_dataset.unlabeled_indices(),
            gamma=config.gamma if config.use_progressive_mining else 0.0,
            warmup_epochs=config.mining_warmup_epochs,
            epochs_to_max=config.mining_epochs_to_max,
        )
        self.projector = None
        self.projector_info = {}
        self.log_path = os.path.join(config.output_dir, "training_log.jsonl")
        self.checkpoint_extra = {}
        ensure_dir(config.output_dir)
        if os.path.exists(self.log_path):
            os.remove(self.log_path)

    def _sample_pair_indices(self, n_pairs: int):
        real_idx = self.train_dataset.known_real_indices()
        fake_idx = self.miner.all_fake_indices_for_training()
        if len(real_idx) == 0 or len(fake_idx) == 0:
            raise RuntimeError("Need at least one known real and one known/pseudo fake review for preference learning.")

        # Group-aware pair sampling when product/rating keys exist.
        group_to_real = {}
        group_to_fake = {}
        for idx in real_idx:
            group_to_real.setdefault(self.train_dataset.group_keys[int(idx)], []).append(int(idx))
        for idx in fake_idx:
            group_to_fake.setdefault(self.train_dataset.group_keys[int(idx)], []).append(int(idx))
        shared_groups = [g for g in group_to_real if g in group_to_fake]

        winners, losers = [], []
        if shared_groups:
            for _ in range(n_pairs):
                g = shared_groups[np.random.randint(len(shared_groups))]
                winners.append(np.random.choice(group_to_real[g]))
                losers.append(np.random.choice(group_to_fake[g]))
        else:
            winners = np.random.choice(real_idx, size=n_pairs, replace=True).tolist()
            losers = np.random.choice(fake_idx, size=n_pairs, replace=True).tolist()
        return np.asarray(winners, dtype=np.int64), np.asarray(losers, dtype=np.int64)

    @torch.no_grad()
    def _collect_fake_features_for_projector(self) -> torch.Tensor:
        fake_idx = self.miner.all_fake_indices_for_training()
        if len(fake_idx) == 0:
            return torch.empty(0)
        feats = []
        self.model.eval()
        bs = self.cfg.eval_batch_size
        for start in range(0, len(fake_idx), bs):
            idx = fake_idx[start : start + bs]
            batch = move_batch_to_device(self.train_dataset.get_batch(idx), self.device)
            out = self.model(batch, projector=None)
            feats.append(out["fake_h"].detach().cpu())
        return torch.cat(feats, dim=0) if feats else torch.empty(0)

    def update_projector(self):
        if not self.cfg.use_projection:
            self.projector, self.projector_info = None, {"enabled": False}
            return
        feats = self._collect_fake_features_for_projector()
        hidden_dim = self.model.classifier[-1].in_features
        self.projector, self.projector_info = build_fake_nullspace_projector(
            feats,
            hidden_dim=hidden_dim,
            threshold=self.cfg.projector_threshold,
            max_features=self.cfg.projector_max_features,
        )
        self.projector_info["enabled"] = True

    def train_step(self) -> Dict[str, float]:
        self.model.train()
        winners, losers = self._sample_pair_indices(self.cfg.batch_size)
        batch_w = move_batch_to_device(self.train_dataset.get_batch(winners), self.device)
        batch_l = move_batch_to_device(self.train_dataset.get_batch(losers), self.device)
        # A mixed CE batch uses winners + losers; pseudo fakes get supervised label 1 for CE only when selected by miner.
        mixed_idx = np.concatenate([winners, losers])
        batch_m = move_batch_to_device(self.train_dataset.get_batch(mixed_idx), self.device)
        # Override loser supervised labels to fake because loser set includes known and pseudo fake.
        mixed_labels = batch_m["supervised_labels"].clone()
        mixed_labels[len(winners) :] = 1.0

        out_w = self.model(batch_w, projector=self.projector, projection_residual=self.cfg.projection_residual)
        out_l = self.model(batch_l, projector=self.projector, projection_residual=self.cfg.projection_residual)
        out_m = self.model(batch_m, projector=self.projector, projection_residual=self.cfg.projection_residual)

        winner_scores = out_w["credibility_score"]
        loser_scores = out_l["credibility_score"]
        rc_stats = {"alpha": 1.0, "calibrated": False}
        if self.calibrator is not None:
            # Calibrate against the classifier head. This is cheap and mirrors the head-only geometry in the DPO codebase.
            params = list(self.model.classifier.parameters())
            winner_scores, loser_scores, rc_stats = self.calibrator(winner_scores, loser_scores, self.cfg.beta, params)

        if self.cfg.use_preference_loss and self.cfg.lambda_pref > 0:
            loss_pref = preference_dpo_loss(winner_scores, loser_scores, beta=self.cfg.beta)
        else:
            loss_pref = torch.zeros((), device=self.device)
        loss_ce = supervised_ce_loss(out_m["fake_logit"], mixed_labels)
        if self.cfg.use_disentanglement and self.cfg.lambda_dis > 0:
            loss_dis = 0.5 * (
                disentanglement_loss(out_w["semantic_h"], out_w["fake_h"])
                + disentanglement_loss(out_l["semantic_h"], out_l["fake_h"])
            )
        else:
            loss_dis = torch.zeros((), device=self.device)
        loss = self.cfg.lambda_pref * loss_pref + self.cfg.lambda_ce * loss_ce + self.cfg.lambda_dis * loss_dis

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.cfg.max_grad_norm and self.cfg.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()

        return {
            "loss": float(loss.detach().cpu()),
            "loss_pref": float(loss_pref.detach().cpu()),
            "loss_ce": float(loss_ce.detach().cpu()),
            "loss_dis": float(loss_dis.detach().cpu()),
            "rc_alpha": float(rc_stats.get("alpha", 1.0)),
            "rc_rho": float(rc_stats.get("rho", 0.0)) if rc_stats.get("calibrated") else 0.0,
        }

    @torch.no_grad()
    def predict_dataset(self, dataset) -> Dict[str, np.ndarray]:
        self.model.eval()
        logits, labels = [], []
        bs = self.cfg.eval_batch_size
        indices = np.arange(len(dataset), dtype=np.int64)
        for start in range(0, len(indices), bs):
            idx = indices[start : start + bs]
            batch = move_batch_to_device(dataset.get_batch(idx), self.device)
            out = self.model(batch, projector=self.projector, projection_residual=self.cfg.projection_residual)
            logits.append(out["fake_logit"].detach().cpu().numpy())
            labels.append(batch["labels"].detach().cpu().numpy())
        return {"logits": np.concatenate(logits), "labels": np.concatenate(labels)}

    def evaluate(self, dataset=None) -> Dict[str, float]:
        dataset = dataset or self.valid_dataset
        if dataset is None:
            return {}
        pred = self.predict_dataset(dataset)
        return compute_binary_metrics(pred["labels"], pred["logits"])

    def save_checkpoint(self, path: str, extra: Optional[Dict] = None) -> None:
        ckpt = {
            "model_state_dict": self.model.state_dict(),
            "config": asdict(self.cfg),
            "projector": self.projector,
            "projector_info": self.projector_info,
            "extra": {**getattr(self, "checkpoint_extra", {}), **(extra or {})},
        }
        torch.save(ckpt, path)

    def fit(self):
        save_json(asdict(self.cfg), os.path.join(self.cfg.output_dir, "train_config.json"))
        best_score = -1e9
        best_epoch = -1
        bad_epochs = 0

        for epoch in range(1, self.cfg.epochs + 1):
            mining_info = self.miner.update(self.model, self.train_dataset, self.device, epoch, self.cfg.eval_batch_size)
            self.update_projector()

            accum = []
            pbar = tqdm(range(self.cfg.steps_per_epoch), desc=f"Epoch {epoch}/{self.cfg.epochs}", leave=False)
            for _ in pbar:
                step_stats = self.train_step()
                accum.append(step_stats)
                pbar.set_postfix({"loss": f"{step_stats['loss']:.4f}", "alpha": f"{step_stats['rc_alpha']:.3f}"})

            mean_stats = {k: float(np.mean([s[k] for s in accum])) for k in accum[0]}
            val_metrics = self.evaluate(self.valid_dataset) if self.valid_dataset is not None else {}
            record = {
                "epoch": epoch,
                **mean_stats,
                "mining": mining_info,
                "projector": self.projector_info,
                "valid": val_metrics,
            }
            append_jsonl(record, self.log_path)

            score = val_metrics.get(self.cfg.metric_for_best, -mean_stats["loss"])
            if score > best_score:
                best_score = score
                best_epoch = epoch
                bad_epochs = 0
                if self.cfg.save_checkpoints:
                    self.save_checkpoint(os.path.join(self.cfg.output_dir, "best.pt"), extra={"best_epoch": best_epoch, "best_score": best_score})
                else:
                    save_json({"best_epoch": best_epoch, "best_score": best_score}, os.path.join(self.cfg.output_dir, "best_checkpoint_info.json"))
                save_json(val_metrics, os.path.join(self.cfg.output_dir, "metrics.json"))
            else:
                bad_epochs += 1
                if self.cfg.early_stop_patience > 0 and bad_epochs >= self.cfg.early_stop_patience:
                    break

        return {"best_epoch": best_epoch, "best_score": best_score}
