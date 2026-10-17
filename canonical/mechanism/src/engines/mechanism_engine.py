"""Independent reviewer ablations; the frozen Canonical modules are unchanged.

The caller supplies authenticated observed-only inputs and enforces execution
authorization, runtime identity, source hashes and output no-overwrite checks.
This module does not launch queues, read formal test inputs or dispatch APIs.
"""
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import time

import numpy as np
import torch

from pdpl_frd.canonical_data import GroupAwarePairSampler
from pdpl_frd.canonical_evaluation import operating_metrics, probabilities, validation_analysis
from pdpl_frd.canonical_math import build_paper_projector, mine_candidates, paper_calibration
from pdpl_frd.canonical_runtime import file_sha256, json_bytes, write_json
from pdpl_frd.losses import disentanglement_loss, preference_dpo_loss, supervised_ce_loss
from pdpl_frd.reproducibility import rng_state_snapshot, state_sha256

REPLICATES = ("replicate_1", "replicate_2")
VARIANTS = {
    "no_mining": {"intervention": "Q always empty; K-only SVD; no U scoring or U pairs", "ce_mask": "observed_only"},
    "no_disentanglement": {"intervention": "single semantic branch for classifier and cosine mining; no fake branch/SVD/orthogonality; preference and original alpha RC retained", "ce_mask": "observed_only"},
    "no_preference_loss": {"intervention": "remove preference loss and its RC path; CE + .05 orthogonality", "ce_mask": "observed_only"},
    "no_reward_calibration": {"intervention": "raw credibility scores; alpha=alpha_inverse=1; retain preference/mining/projection/orthogonality", "ce_mask": "observed_only"},
}


def ablation_objective(variant, out_w, out_l, out_m, targets, math_config, classifier_parameters):
    if variant not in VARIANTS:
        raise ValueError("Unknown authorized mechanism ablation")
    if variant == "no_preference_loss":
        pref = out_m["fake_logit"].new_zeros(())
        rc = {"status": "not_applicable_preference_removed"}
    else:
        if variant == "no_reward_calibration":
            w, l = out_w["credibility_score"], out_l["credibility_score"]
            if not torch.isfinite(w).all() or not torch.isfinite(l).all():
                raise FloatingPointError("Nonfinite uncalibrated credibility scores")
            rc = {"status": "reward_calibration_removed", "calibrated": False,
                  "alpha": 1.0, "alpha_inverse": 1.0,
                  "gradient_norm_parameters": "not_computed",
                  "score_upstream_gradient_multiplier": 1.0}
        else:
            w, l, rc = paper_calibration(out_w["credibility_score"], out_l["credibility_score"],
                                         math_config["preference_beta"], classifier_parameters)
        pref = preference_dpo_loss(w, l, beta=math_config["preference_beta"])
    ce = supervised_ce_loss(out_m["fake_logit"], targets)
    if variant == "no_disentanglement":
        dis = ce.new_zeros(())
    else:
        dis = .5 * (disentanglement_loss(out_w["semantic_h"], out_w["fake_h"])
                    + disentanglement_loss(out_l["semantic_h"], out_l["fake_h"]))
    loss = math_config["lambda_ce"] * ce + math_config["lambda_pref"] * pref + math_config["lambda_dis"] * dis
    return loss, ce, pref, dis, rc



class MechanismEngine:
    def __init__(self, model, train, valid, data, common, math_config, output, replicate, run_context, device, *, variant):
        if replicate not in REPLICATES:
            raise ValueError("Unknown replicate")
        if variant not in VARIANTS:
            raise ValueError("Unknown authorized ablation")
        if data.mask["line"] not in ("A", "B"):
            raise ValueError("Unknown data protocol")
        self.variant = variant
        if variant == "no_disentanglement":
            if hasattr(model, "fake_learner") or model.use_disentanglement:
                raise ValueError("No-disentanglement requires the single semantic architecture")
        elif not hasattr(model, "fake_learner") or not model.use_disentanglement:
            raise ValueError("Remaining mechanisms require the original dual-branch architecture")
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
        if self.variant == "no_mining" and len(previous_q):
            raise ValueError("No-mining Q must remain empty from initialization")
        reference = np.union1d(self.data.train.known_fake_indices(), previous_q)
        unlabeled = self.data.train.unlabeled_indices()
        reference_features = self.fake_features(reference)
        if self.variant == "no_disentanglement":
            self.projector = None
            info = {"status": "not_applicable_single_semantic_branch"}
        else:
            self.projector, info = build_paper_projector(reference_features, threshold=self.math["projection_xi"])
        if self.variant == "no_mining":
            selected, scores = np.empty(0, dtype=np.int64), None
            score_file, selection_epoch = None, None
        else:
            unlabeled_features = self.fake_features(unlabeled)
            selected, scores = mine_candidates(unlabeled_features, reference_features, unlabeled, epoch,
                                               total_epochs=self.common["epochs"])
            score_file, selection_epoch = f"epoch_{epoch}_mining_scores.npy", epoch
            np.save(self.output / score_file, scores, allow_pickle=False)
        self.q = np.sort(selected)
        torch.save(self.projector, self.output / f"epoch_{epoch}_projector.pt")
        record = {"epoch": epoch, "source_optimizer_steps": self.global_step,
                  "variant": self.variant, "selection_refreshed": self.variant != "no_mining",
                  "selection_source_epoch": selection_epoch, "score_file": score_file,
                  "previous_Q": previous_q.tolist(), "reference_indices": reference.tolist(),
                  "reference_sample_ids": [self.data.train.sample_ids[i] for i in reference],
                  "reference_features_sha256": state_sha256(reference_features),
                  "unlabeled_indices_sha256": state_sha256(unlabeled),
                  "scores_sha256": state_sha256(scores), "selected_ranked_indices": selected.tolist(),
                  "selected_sample_ids": [self.data.train.sample_ids[i] for i in self.q],
                  "selected_count": len(self.q), "Q_sha256": state_sha256(self.q),
                  "projector_sha256": state_sha256(self.projector), "projector_info": info,
                  "projection_source": "not_applicable" if self.variant == "no_disentanglement" else "K_union_previous_Q",
                  "mining_feature_space": "semantic_h" if self.variant == "no_disentanglement" else "fake_h",
                  "mining_status": "disabled_Q_empty" if self.variant == "no_mining" else "original_progressive_cosine",
                  "hidden_truth_diagnostics": "not_accessed"}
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
        loss, ce, pref, dis, rc = ablation_objective(
            self.variant, out_w, out_l, out_m, targets, self.math, self.model.classifier.parameters())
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
        config = {"common": self.common, "paper_spec_math": self.math, "context": self.context, "ablation": VARIANTS[self.variant]}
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
                    print(f"{self.replicate} epoch {epoch}: ablation {self.variant} round boundary", flush=True)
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
                        from checkpoint_storage import commit
                        commit(temporary, self.output / "best.pt", self.replicate)
                        write_json(self.output / f"epoch_{epoch}_best_saved.json", {"sha256": file_sha256(self.output / "best.pt"), "state": state})
                    print(f"{self.replicate} epoch {epoch} completed in {time.monotonic()-started:.1f}s; validation Macro-F1@.5={metrics['macro_f1']:.9f}", flush=True)
            if self.global_step != self.common["total_optimizer_steps"]:
                raise ValueError("Incomplete optimizer budget")
            write_json(self.output / "final_state.json", self.state_record())
            # Only load this runner's own newly written checkpoint, never user/untrusted weights.
            checkpoint = torch.load(self.output / "best.pt", map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model"])
            self.projector = None if checkpoint["projector"] is None else checkpoint["projector"].detach().cpu()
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
            identity = {"dataset": self.data.mask["dataset"], "seed": self.data.mask["seed"], "line": self.data.mask["line"], "method": self.variant, "replicate": self.replicate}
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
            write_json(self.output / "completion.json", {"status": "COMPLETE_MECHANISM_REPLICATE_GATE_PENDING", "identity": identity,
                       "optimizer_steps": self.global_step, "selected_epoch": self.selected_epoch,
                       "best_model_sha256": checkpoint["state"]["model_sha256"],
                       "best_projector_sha256": checkpoint["state"]["projector_sha256"], "artifacts": artifacts,
                       "test_exported": False, "hidden_U_audit_performed": False})
        except Exception as exc:
            write_json(self.output / "failure.json", {"type": type(exc).__name__, "message": str(exc),
                       "optimizer_steps_completed": self.global_step, "action": "STOP_NO_OTHER_CONFIGS"})
            raise


from pdpl_frd.canonical_ce_runtime import SharedCEModel
from pdpl_frd.canonical_runtime import make_transformer_model
from pdpl_frd.model import PDPLFakeReviewModel, TransformerTextEncoder


class SingleSemanticModel(SharedCEModel):
    """Historical shared-only construction; original forward functions reused.

    There is no fake_learner parameter/module. In the original disentangle
    function use_disentanglement=False makes the normalized semantic feature
    supply both classifier and mining roles. It is not a frozen fake branch.
    """
    encode_base = PDPLFakeReviewModel.encode_base
    disentangle = PDPLFakeReviewModel.disentangle
    apply_projection = PDPLFakeReviewModel.apply_projection
    forward = PDPLFakeReviewModel.forward

    def __init__(self, encoder_factory, hidden_dim, dropout, seed):
        super().__init__(encoder_factory, hidden_dim, dropout, seed)
        self.encoder_type = "canonical_single_semantic"
        self.use_llm_features = False
        self.use_disentanglement = False
        self.signal_projection = None


def make_model(snapshot, common, seed, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown mechanism variant")
    if variant == "no_disentanglement":
        return SingleSemanticModel(lambda: TransformerTextEncoder(str(snapshot), local_files_only=True),
                                   common["hidden_dim"], common["dropout"], seed)
    return make_transformer_model(snapshot, common, seed)
