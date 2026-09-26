"""Exact frozen engine; portable dispatch is in canonical.train."""
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .canonical_data import GroupAwarePairSampler
from .canonical_evaluation import operating_metrics, probabilities, validation_analysis
from .canonical_math import build_paper_projector, mine_candidates, paper_calibration
from .canonical_runtime import json_bytes, write_json, file_sha256
from .losses import disentanglement_loss, preference_dpo_loss, supervised_ce_loss
from .reproducibility import rng_state_snapshot, state_sha256
REPLICATES = ("replicate_1", "replicate_2")


class PaperSpecEngine:
    def __init__(self, model, train, valid, data, common, math_config, output, replicate, run_context, device):
        if replicate not in REPLICATES:
            raise ValueError("Unknown replicate")
        self.model = model.to(device)
        self.train, self.valid, self.data = train, valid, data
        self.common, self.math = common, math_config
        self.output, self.replicate = Path(output), replicate
        self.context, self.device = run_context, torch.device(device)
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=common["learning_rate"], weight_decay=common["weight_decay"])
        self.sampler = GroupAwarePairSampler(data.train, data.mask["seed"])
        self.projector = None
        self.q = np.empty(0, dtype=np.int64)
        self.global_step = 0

    def state_record(self):
        return {"model_sha256": state_sha256(self.model.state_dict()),
                "optimizer_sha256": state_sha256(self.optimizer.state_dict()),
                "rng_sha256": state_sha256(rng_state_snapshot()), "sampler_sha256": state_sha256(self.sampler.state_dict()),
                "projector_sha256": state_sha256(self.projector), "Q_sha256": state_sha256(self.q),
                "optimizer_steps": self.global_step}

    @torch.no_grad()
    def fake_features(self, indices):
        self.model.eval()
        rows = []
        size = self.common["evaluation_batch_size"]
        for start in range(0, len(indices), size):
            out = self.model(self.train.batch(indices[start:start + size], self.device), projector=None)
            rows.append(out["fake_h"].detach().cpu())
        return torch.cat(rows) if rows else torch.empty((0, self.common["hidden_dim"]), dtype=torch.float32)

    @torch.no_grad()
    def validation_logits(self):
        self.model.eval()
        rows = []
        size = self.common["evaluation_batch_size"]
        for start in range(0, len(self.data.valid), size):
            indices = np.arange(start, min(start + size, len(self.data.valid)))
            out = self.model(self.valid.batch(indices, self.device), projector=self.projector,
                             projection_residual=self.math["projection_delta"])
            rows.append(out["fake_logit"].detach().cpu().numpy())
        logits = np.concatenate(rows)
        if not np.isfinite(logits).all():
            raise FloatingPointError("Non-finite validation logits")
        return logits

    def epoch_mining(self, epoch):
        previous_q = self.q.copy()
        reference = np.union1d(self.data.train.known_fake_indices(), previous_q)
        unlabeled = self.data.train.unlabeled_indices()
        reference_features = self.fake_features(reference)
        # Always CPU, with full F. There is no runtime fallback/backend choice.
        self.projector, info = build_paper_projector(reference_features, threshold=self.math["projection_xi"])
        unlabeled_features = self.fake_features(unlabeled)
        selected, scores = mine_candidates(unlabeled_features, reference_features, unlabeled, epoch,
                                           total_epochs=self.common["epochs"])
        self.q = np.sort(selected)
        np.save(self.output / f"epoch_{epoch}_mining_scores.npy", scores, allow_pickle=False)
        torch.save(self.projector, self.output / f"epoch_{epoch}_projector.pt")
        record = {"epoch": epoch, "source_optimizer_steps": self.global_step,
                  "previous_Q": previous_q.tolist(), "reference_indices": reference.tolist(),
                  "reference_sample_ids": [self.data.train.sample_ids[i] for i in reference],
                  "reference_features_sha256": state_sha256(reference_features),
                  "unlabeled_indices_sha256": state_sha256(unlabeled),
                  "scores_sha256": state_sha256(scores), "selected_ranked_indices": selected.tolist(),
                  "selected_sample_ids": [self.data.train.sample_ids[i] for i in self.q],
                  "selected_count": len(self.q), "Q_sha256": state_sha256(self.q),
                  "projector_sha256": state_sha256(self.projector), "projector_info": info,
                  "projection_source": "K_union_previous_Q", "hidden_truth_diagnostics": "not_accessed"}
        write_json(self.output / f"epoch_{epoch}_mining.json", record)
        return record

    def train_step(self, epoch, step):
        self.model.train()
        winners, losers = self.sampler.sample(self.q, n_pairs=self.common["pairs_per_step"])
        indices = np.r_[winners, losers]
        targets = self.train.labels[torch.as_tensor(indices)].to(self.device)
        # Three original independent forward calls, in the original order.
        out_w = self.model(self.train.batch(winners, self.device), self.projector, self.math["projection_delta"])
        out_l = self.model(self.train.batch(losers, self.device), self.projector, self.math["projection_delta"])
        out_m = self.model(self.train.batch(indices, self.device), self.projector, self.math["projection_delta"])
        w, l, rc = paper_calibration(out_w["credibility_score"], out_l["credibility_score"],
                                     self.math["preference_beta"], self.model.classifier.parameters())
        pref = preference_dpo_loss(w, l, beta=self.math["preference_beta"])
        ce = supervised_ce_loss(out_m["fake_logit"], targets)
        dis = .5 * (disentanglement_loss(out_w["semantic_h"], out_w["fake_h"])
                    + disentanglement_loss(out_l["semantic_h"], out_l["fake_h"]))
        loss = self.math["lambda_ce"] * ce + self.math["lambda_pref"] * pref + self.math["lambda_dis"] * dis
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite Paper-Spec loss; no parameter/threshold fallback")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.common["max_grad_norm"], error_if_nonfinite=True)
        self.optimizer.step()
        self.global_step += 1
        target_list = targets.detach().cpu().tolist()
        sampling = {"epoch": epoch, "epoch_step": step, "optimizer_step": self.global_step,
                    "winner_indices": winners.tolist(), "loser_indices": losers.tolist(),
                    "input_sample_ids": [self.data.train.sample_ids[i] for i in indices],
                    "observed_targets": target_list, "ce_mask": [v >= 0 for v in target_list],
                    "input_order": "winners_then_losers", "Q_sha256": state_sha256(self.q)}
        metrics = {"epoch": epoch, "epoch_step": step, "optimizer_step": self.global_step,
                   "loss": float(loss.detach().cpu()), "ce": float(ce.detach().cpu()),
                   "preference": float(pref.detach().cpu()), "disentanglement": float(dis.detach().cpu()),
                   "gradient_norm_before_clip": float(norm.detach().cpu()), "RC": rc,
                   "input_rows": len(indices), "CE_unmasked_rows": sum(v >= 0 for v in target_list),
                   "pseudo_rows": sum(v == -1 for v in target_list)}
        return sampling, metrics

    def fit(self):
        self.output.mkdir(parents=True, exist_ok=False)
        config = {"common": self.common, "paper_spec_math": self.math, "context": self.context}
        write_json(self.output / "run_config.json", {**config, "replicate": self.replicate})
        write_json(self.output / "initialization.json", {**self.model.initialization_hashes(),
                   "state_before_mining": self.state_record(), "optimizer_defaults": self.optimizer.defaults,
                   "supervised_warmup": "not_applicable"})
        self.selected_epoch = None
        best_score = -1.0
        try:
            with (self.output / "sampling_trajectory.jsonl").open("xb") as samples, (self.output / "training_trajectory.jsonl").open("xb") as trajectory:
                for epoch in range(1, self.common["epochs"] + 1):
                    started = time.monotonic()
                    print(f"{self.replicate} epoch {epoch}: previous-Q projection and cosine mining", flush=True)
                    self.epoch_mining(epoch)
                    for step in range(1, self.common["optimizer_steps_per_epoch"] + 1):
                        sampling, metrics = self.train_step(epoch, step)
                        samples.write(json_bytes(sampling)); trajectory.write(json_bytes(metrics))
                        if step % 20 == 0 or step == self.common["optimizer_steps_per_epoch"]:
                            samples.flush(); trajectory.flush()
                            print(f"{self.replicate} epoch {epoch} step {step}: total {self.global_step}/{self.common['total_optimizer_steps']} loss={metrics['loss']:.7f}", flush=True)
                    samples.flush(); trajectory.flush(); os.fsync(samples.fileno()); os.fsync(trajectory.fileno())
                    state = self.state_record()
                    logits = self.validation_logits()
                    metrics = operating_metrics(self.valid.labels.numpy(), probabilities(logits), .5)
                    np.save(self.output / f"epoch_{epoch}_validation_logits.npy", logits, allow_pickle=False)
                    write_json(self.output / f"epoch_{epoch}_state.json", state)
                    write_json(self.output / f"epoch_{epoch}_validation.json", metrics)
                    if metrics["macro_f1"] > best_score:
                        best_score = metrics["macro_f1"]; self.selected_epoch = epoch
                        checkpoint = {"model": self.model.state_dict(), "projector": self.projector,
                                      "optimizer": self.optimizer.state_dict(), "sampler": self.sampler.state_dict(),
                                      "RNG": rng_state_snapshot(), "epoch": epoch, "state": state}
                        temporary = self.output / "best.pending.pt"
                        torch.save(checkpoint, temporary)
                        os.replace(temporary, self.output / "best.pt")
                        write_json(self.output / f"epoch_{epoch}_best_saved.json", {"sha256": file_sha256(self.output / "best.pt"), "state": state})
                    print(f"{self.replicate} epoch {epoch} completed in {time.monotonic()-started:.1f}s; validation Macro-F1@.5={metrics['macro_f1']:.9f}", flush=True)
            if self.global_step != self.common["total_optimizer_steps"]:
                raise ValueError("Incomplete optimizer budget")
            write_json(self.output / "final_state.json", self.state_record())
            # Only load this runner's own newly written checkpoint, never user/untrusted weights.
            checkpoint = torch.load(self.output / "best.pt", map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model"])
            self.projector = checkpoint["projector"].detach().cpu()
            if state_sha256(self.model.state_dict()) != checkpoint["state"]["model_sha256"]:
                raise ValueError("Restored best model hash mismatch")
            if state_sha256(self.projector) != checkpoint["state"]["projector_sha256"]:
                raise ValueError("Restored best projector hash mismatch")
            if state_sha256(checkpoint["optimizer"]) != checkpoint["state"]["optimizer_sha256"]:
                raise ValueError("Saved best optimizer hash mismatch")
            restored = self.validation_logits()
            expected = np.load(self.output / f"epoch_{self.selected_epoch}_validation_logits.npy", allow_pickle=False)
            if not np.array_equal(restored, expected):
                raise ValueError("Restored validation logits differ from selected epoch")
            np.save(self.output / "best_validation_logits.npy", restored, allow_pickle=False)
            analysis = validation_analysis(self.valid.labels.numpy(), restored)
            write_json(self.output / "validation_analysis.json", analysis)
            identity = {"dataset": self.data.mask["dataset"], "seed": self.data.mask["seed"], "line": "A", "method": "paper_spec_pdpl", "replicate": self.replicate}
            scores = probabilities(restored)
            with (self.output / "validation_predictions.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["sample_id", "split", "label", "logit", "probability", "prediction_fixed_0_5",
                                 "prediction_validation_macro_f1", "replicate", "checkpoint_content_hash"])
                for sid, label, logit, score in zip(self.data.valid.sample_ids, self.valid.labels.tolist(), restored.tolist(), scores.tolist()):
                    writer.writerow([sid, "validation", label, logit, score, int(score >= .5),
                                     int(score >= analysis["selected_threshold"]), self.replicate, checkpoint["state"]["model_sha256"]])
            write_json(self.output / "thresholds.json", {"identity": identity, "analysis": analysis,
                       "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                       "run_config_sha256": file_sha256(self.output / "run_config.json"),
                       "validation_predictions_sha256": file_sha256(self.output / "validation_predictions.csv"),
                       "validation_logits_sha256": file_sha256(self.output / "best_validation_logits.npy"),
                       "validation_labels_sha256": state_sha256(self.valid.labels),
                       "checkpoint_content_sha256": checkpoint["state"]["model_sha256"],
                       "checkpoint_file_sha256": file_sha256(self.output / "best.pt"), "test_exported": False})
            write_json(self.output / "sampling_manifest.json", {"identity": identity, "optimizer_steps": self.global_step,
                       "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
                       "sampling_trajectory_sha256": file_sha256(self.output / "sampling_trajectory.jsonl"),
                       "mask_sha256": self.data.mask["mask_sha256"], "source_hashes": self.context["source_hashes"],
                       "run_config_sha256": file_sha256(self.output / "run_config.json"), "sealed": True})
            artifacts = {p.name: file_sha256(p) for p in sorted(self.output.iterdir()) if p.is_file()}
            write_json(self.output / "completion.json", {"status": "COMPLETE_A3_REPLICATE_GATE_PENDING", "identity": identity,
                       "optimizer_steps": self.global_step, "selected_epoch": self.selected_epoch,
                       "best_model_sha256": checkpoint["state"]["model_sha256"],
                       "best_projector_sha256": checkpoint["state"]["projector_sha256"], "artifacts": artifacts,
                       "test_exported": False, "hidden_U_audit_performed": False})
        except Exception as exc:
            write_json(self.output / "failure.json", {"type": type(exc).__name__, "message": str(exc),
                       "optimizer_steps_completed": self.global_step, "action": "STOP_NO_OTHER_CONFIGS"})
            raise
