"""Paper-Spec A3 execution with sealed per-replicate trajectories and exact gate.

The public entry point allows only A/Amazon/seed42, two independent full runs.
The reusable epoch engine also serves tiny synthetic CPU integration fixtures.
No test split, A1/A2 training, B execution or method revision is dispatched here.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from .canonical_data import GroupAwarePairSampler, prepare_canonical_data
from .canonical_evaluation import operating_metrics, probabilities, validation_analysis
from .canonical_math import build_paper_projector, mine_candidates, paper_calibration
from .canonical_runtime import (TokenizedView, configure, environment_record, file_sha256,
                                json_bytes, make_transformer_model, verify_model_cache, write_json)
from .losses import disentanglement_loss, preference_dpo_loss, supervised_ce_loss
from .reproducibility import rng_state_snapshot, state_sha256

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "experiments/canonical_original_v1"
STAGE = "A3_amazon_seed42_full_repro_only"
REPLICATES = ("replicate_1", "replicate_2")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_hashes():
    names = ["canonical_runner.py", "canonical_runtime.py", "canonical_evaluation.py", "canonical_math.py",
             "canonical_data.py", "model.py", "losses.py", "reproducibility.py"]
    return {"pdpl_frd/" + name: file_sha256(ROOT / "pdpl_frd" / name) for name in names}


def require_stage_authorized():
    policy = read_json(FROZEN / "launch_policy.json")
    stage = policy.get("canonical_gate_stage", {})
    if (stage.get("id") != STAGE or stage.get("authorized") is not True or
            stage.get("allowed_replicates") != list(REPLICATES) or
            stage.get("allowed_config") != "A/amazon_cg_or/seed_42/paper_spec_pdpl" or
            stage.get("optimizer_steps_per_replicate") != 1000 or
            policy.get("training_launch_allowed") is not False):
        raise RuntimeError("Only the user-authorized A3 Amazon seed42 duplicate gate may run; old/general launches remain held")
    manifest = read_json(FROZEN / "canonical_runner_manifest.json")
    for entry in manifest["files"]:
        if file_sha256(ROOT / entry["path"]) != entry["sha256"]:
            raise ValueError("Sealed runner/input mismatch: " + entry["path"])
    return manifest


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
        self.sampler = GroupAwarePairSampler(data.train, 42)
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
            identity = {"dataset": self.data.mask["dataset"], "seed": 42, "line": "A", "method": "paper_spec_pdpl", "replicate": self.replicate}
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


def sealed_sampling_for_replay(source_dir, expected_replicate):
    """A2_i must read A3_i's on-disk sealed trace; no regeneration or selection."""
    if expected_replicate not in REPLICATES:
        raise ValueError("Invalid replay replicate")
    directory = Path(source_dir)
    manifest = read_json(directory / "sampling_manifest.json")
    identity = manifest["identity"]
    gate = read_json(directory.parent / "reproducibility_report.json")
    if (directory.name != expected_replicate or gate.get("status") != "PASS" or gate.get("expected_steps_per_replicate") != 1000
            or gate.get("stage") != STAGE or
            identity != {"dataset": "amazon_cg_or", "seed": 42, "line": "A", "method": "paper_spec_pdpl", "replicate": expected_replicate}
            or manifest["sealed"] is not True or manifest["optimizer_steps"] != 1000):
        raise ValueError("Replay identity/replicate/budget mismatch")
    payload = (directory / "sampling_trajectory.jsonl").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest["sampling_trajectory_sha256"]:
        raise ValueError("Replay trace hash mismatch")
    if file_sha256(directory / "run_config.json") != manifest["run_config_sha256"]:
        raise ValueError("Replay source config mismatch")
    rows = [json.loads(line) for line in payload.splitlines()]
    if len(rows) != 1000 or [row["optimizer_step"] for row in rows] != list(range(1, 1001)):
        raise ValueError("Incomplete or unordered replay trajectory")
    for row in rows:
        targets = row["observed_targets"]
        if (len(row["input_sample_ids"]) != 32 or len(targets) != 32 or
                targets[:16] != [0] * 16 or any(t not in (-1, 1) for t in targets[16:]) or
                row["ce_mask"] != [target >= 0 for target in targets]):
            raise ValueError("Replay observed-label CE mask mismatch")
    return rows


def compare_replicates(pair_dir, expected_steps=1000):
    directory = Path(pair_dir)
    first, second = (directory / r for r in REPLICATES)
    checks = []
    def check(name, value):
        checks.append({"check": name, "passed": bool(value)})
    completions = [read_json(p / "completion.json") for p in (first, second)]
    for p, complete in zip((first, second), completions):
        check(p.name + ":identity", complete["identity"]["replicate"] == p.name and complete["identity"]["method"] == "paper_spec_pdpl")
        check(p.name + ":full_budget", complete["optimizer_steps"] == expected_steps and not complete["test_exported"])
        for name, digest in complete["artifacts"].items():
            check(p.name + ":integrity:" + name, file_sha256(p / name) == digest)
        for name in ("sampling_trajectory.jsonl", "training_trajectory.jsonl"):
            rows = [json.loads(line) for line in (p / name).read_text(encoding="utf-8").splitlines()]
            check(p.name + ":complete_step_trace:" + name, len(rows) == expected_steps
                  and [row["optimizer_step"] for row in rows] == list(range(1, expected_steps + 1)))
    configs = [read_json(p / "run_config.json") for p in (first, second)]
    for config in configs:
        config.pop("replicate")
    check("same_config_source_environment_inputs", configs[0] == configs[1])
    check("initialization_shared_private_full_and_rng", read_json(first / "initialization.json") == read_json(second / "initialization.json"))
    epochs = configs[0]["common"]["epochs"]
    equality_names = ["sampling_trajectory.jsonl", "training_trajectory.jsonl", "final_state.json", "validation_analysis.json"]
    for epoch in range(1, epochs + 1):
        equality_names += [f"epoch_{epoch}_mining.json", f"epoch_{epoch}_state.json", f"epoch_{epoch}_validation.json"]
    for name in equality_names:
        check("exact_equal:" + name, file_sha256(first / name) == file_sha256(second / name))
    maximum_difference = 0.0
    for name in [f"epoch_{e}_validation_logits.npy" for e in range(1, epochs + 1)] + ["best_validation_logits.npy"]:
        a, b = (np.load(p / name, allow_pickle=False) for p in (first, second))
        check("all_validation_logits:" + name, np.array_equal(a, b))
        maximum_difference = max(maximum_difference, float(np.max(np.abs(a.astype(float) - b.astype(float)))))
    for key in ("selected_epoch", "best_model_sha256", "best_projector_sha256"):
        check(key, completions[0][key] == completions[1][key])
    passed = all(c["passed"] for c in checks)
    report = {"status": "PASS" if passed else "FAIL", "stage": STAGE, "expected_steps_per_replicate": expected_steps,
              "execution_scope": configs[0]["context"].get("execution_scope", "real_A3_GPU_gate"),
              "max_abs_validation_logit_diff": maximum_difference, "checks": checks,
              "allowed_next_action": "REPORT_TO_USER_THEN_STOP", "other_methods_started": False,
              "test_exported": False, "validation_only": True}
    write_json(directory / "reproducibility_report.json", report)
    failures = [c["check"] for c in checks if not c["passed"]]
    (directory / "reproducibility_report.md").write_text(
        "# Reproducibility gate: " + report["execution_scope"] + "\n\nStatus: **" + report["status"] + "**.\n\n"
        + f"Independent optimizer steps: {expected_steps} + {expected_steps}.\n\n"
        + f"Maximum validation logit difference: {maximum_difference}.\n\n"
        + "Failed checks: " + (", ".join(failures) if failures else "none") + ".\n\n"
        + "No A1/A2/B/other seed or dataset started. No test export. Stop here for user decision.\n", encoding="utf-8")
    return report


def preflight(snapshot):
    manifest = require_stage_authorized()
    registry = read_json(FROZEN / "protocol_registry.json")
    common = registry["common_config"]
    if (common["epochs"], common["optimizer_steps_per_epoch"], common["total_optimizer_steps"]) != (5, 200, 1000):
        raise ValueError("Frozen full budget mismatch")
    official = read_json(FROZEN / "model_official_manifest.json")
    weights = verify_model_cache(snapshot, official, common)
    data = prepare_canonical_data(ROOT / "data/revision_clean", "amazon_cg_or", 42, "A",
                                  FROZEN / "masks/A/amazon_cg_or/seed_42.json", FROZEN / "data_manifest.json", FROZEN / "protocol_registry.json")
    return {"stage": STAGE, "manifest_sha256": file_sha256(FROZEN / "canonical_runner_manifest.json"),
            "model_cache": weights, "data": data.provenance,
            "counts": {k: len(data.mask[k]["indices"]) for k in ("R", "K", "U")}, "test_files_opened": 0}, registry, data


def run_one(snapshot, pair_dir, replicate):
    if replicate not in REPLICATES:
        raise ValueError("Only the two authorized replicas can run")
    configure(42)
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable: do not substitute CPU performance training or change frozen batch/config")
    context, registry, data = preflight(snapshot)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    common = registry["common_config"]
    train, valid = (TokenizedView(view, tokenizer, common["max_length"]) for view in (data.train, data.valid))
    model = make_transformer_model(snapshot, common, 42)
    context.update({"source_hashes": source_hashes(), "environment": environment_record(),
                    "execution_scope": "real_A3_GPU_gate", "backbone_configuration": model.encoder.backbone.config.to_dict(),
                    "attention_implementation": model.encoder.backbone.config._attn_implementation,
                    "tokenized_train_sha256": train.fingerprint(), "tokenized_validation_sha256": valid.fingerprint(),
                    "validation_sample_ids": list(data.valid.sample_ids),
                    "validation_labels_sha256": state_sha256(valid.labels),
                    "numeric_conventions": {"fake_features_SVD_and_mining": "CPU_float32_full_F_and_mean_cosine",
                                            "training_forward_order": "winner16_loser16_mixed32", "mixed_precision": False}})
    engine = PaperSpecEngine(model, train, valid, data, common, registry["paper_spec_math"],
                             Path(pair_dir) / replicate, replicate, context, "cuda")
    engine.fit()


def run_pair(snapshot, pair_dir):
    require_stage_authorized()
    directory = Path(pair_dir)
    directory.mkdir(parents=True, exist_ok=False)
    try:
        for replicate in REPLICATES:
            command = [sys.executable, "-m", "pdpl_frd.canonical_runner", "replicate", "--snapshot", str(snapshot),
                       "--pair-dir", str(directory), "--replicate", replicate]
            with (directory / (replicate + ".log")).open("x", encoding="utf-8") as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, bufsize=1)
                for line in process.stdout:
                    print(line, end="", flush=True); log.write(line); log.flush()
                if process.wait() != 0:
                    raise RuntimeError(replicate + " failed; stop without other methods/configurations")
        report = compare_replicates(directory)
        print("A3 reproducibility gate: " + report["status"] + "; stopping for user report", flush=True)
        return 0 if report["status"] == "PASS" else 2
    except Exception as exc:
        if not (directory / "reproducibility_report.json").exists():
            write_json(directory / "reproducibility_report.json", {"status": "INCOMPLETE_OR_FAILED", "error": str(exc),
                       "stage": STAGE, "action": "STOP_REPORT_TO_USER", "other_methods_started": False, "test_exported": False})
        raise


def main():
    parser = argparse.ArgumentParser(description="Only authorized A3 Amazon seed42 full duplicate gate")
    parser.add_argument("action", choices=["preflight", "pair", "replicate", "compare"])
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--pair-dir", type=Path)
    parser.add_argument("--replicate", choices=REPLICATES)
    args = parser.parse_args()
    if args.action == "preflight":
        configure(42)
        report, _, _ = preflight(args.snapshot)
        report.update({"environment": environment_record(), "cuda_available": torch.cuda.is_available(), "training_started": False})
        print(json.dumps(report, indent=2))
    elif args.action == "pair":
        return run_pair(args.snapshot, args.pair_dir)
    elif args.action == "replicate":
        run_one(args.snapshot, args.pair_dir, args.replicate)
    else:
        require_stage_authorized()
        return 0 if compare_replicates(args.pair_dir)["status"] == "PASS" else 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
