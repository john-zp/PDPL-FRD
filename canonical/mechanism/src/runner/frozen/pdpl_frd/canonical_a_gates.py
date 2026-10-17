"""Exact, validation-only gates for the five remaining protocol-A jobs.

Inputs and runtime are authenticated by the stage module. No gate has a reduced
budget/fixture mode, selects a replicate, or rewrites training/source artifacts.
"""
import copy
import json
from pathlib import Path

import numpy as np
import torch

from .canonical_a_a3 import ALLOWED_CONFIGURATIONS, source_hashes as a3_source_hashes
from .canonical_a_data import load_inputs, input_relative_paths
from .canonical_a_ce import sampling_source
from .canonical_data import prepare_canonical_data
from .canonical_evaluation import operating_metrics, probabilities, validation_analysis
from .canonical_runtime import file_sha256, write_json
from .reproducibility import state_sha256

STAGE_ID = "canonical_A_remaining_20260917"
REPLICATES = ("replicate_1", "replicate_2")
CE_METHODS = ("ce_known_label_balanced", "ce_replay")
STEPS = 1000
EPOCHS = 5


def _stage_api():
    from . import canonical_a_stage
    return canonical_a_stage


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _a3_data(api, dataset, seed):
    frozen = api.ROOT / "experiments/canonical_original_v1"
    mask = frozen / f"masks/A/{dataset}/seed_{seed}.json"
    if not mask.is_file():
        raise ValueError("Gate requires the already sealed mask; it cannot create a mask")
    return prepare_canonical_data(api.ROOT / "data/revision_clean", dataset, seed, "A", mask,
                                  frozen / "data_manifest.json", frozen / "protocol_registry.json")


def _location(api, pair_dir, method, dataset, seed):
    if type(seed) is not int or (dataset, seed) not in ALLOWED_CONFIGURATIONS:
        raise ValueError("Gate identity is outside the five remaining protocol-A jobs")
    pair = Path(pair_dir).resolve()
    if pair != (api.output_base(dataset, seed) / method).resolve() or not pair.is_dir():
        raise ValueError("Gate can only report in its existing, designated method pair directory")
    if any((pair / name).exists() for name in ("reproducibility_report.json", "reproducibility_report.md")):
        raise FileExistsError("An existing gate report must not be overwritten")
    return pair


def _required_files(is_a3):
    names = {"run_config.json", "initialization.json", "sampling_trajectory.jsonl", "training_trajectory.jsonl",
             "final_state.json", "validation_analysis.json", "thresholds.json", "validation_predictions.csv",
             "best_validation_logits.npy", "best.pt", "sampling_manifest.json"}
    if not is_a3:
        names.add("file_access_audit.json")
    for epoch in range(1, EPOCHS + 1):
        names.update({f"epoch_{epoch}_state.json", f"epoch_{epoch}_validation.json", f"epoch_{epoch}_validation_logits.npy"})
        if is_a3:
            names.update({f"epoch_{epoch}_mining.json", f"epoch_{epoch}_mining_scores.npy", f"epoch_{epoch}_projector.pt"})
    return names


def _replicate(directory, identity, common, train, valid, check):
    """Validate one full recorded run without running model inference."""
    rep = identity["replicate"]
    is_a3 = identity["method"] == "paper_spec_pdpl"
    config = _read(directory / "run_config.json")
    complete = _read(directory / "completion.json")
    init = _read(directory / "initialization.json")
    context = config["context"]
    check(rep + ":identity", complete["identity"] == identity and
          (config.get("replicate") == rep if is_a3 else config.get("identity") == identity))
    check(rep + ":complete_status", complete["status"] == ("COMPLETE_A3_REPLICATE_GATE_PENDING" if is_a3 else "COMPLETE_CE_REPLICATE_GATE_PENDING"))
    check(rep + ":frozen_common_config", config["common"] == common and
          (common["epochs"], common["optimizer_steps_per_epoch"], common["total_optimizer_steps"]) == (EPOCHS, 200, STEPS))
    check(rep + ":full_budget_no_test", complete["optimizer_steps"] == STEPS and complete["test_exported"] is False)
    check(rep + ":execution_scope", context["execution_scope"] == ("real_A3_GPU_gate" if is_a3 else "real_CE_GPU_gate"))
    artifacts = complete["artifacts"]
    actual = {p.name for p in directory.iterdir() if p.is_file() and p.name != "completion.json"}
    check(rep + ":required_artifacts", _required_files(is_a3).issubset(artifacts))
    check(rep + ":complete_artifact_inventory", actual == set(artifacts))
    check(rep + ":no_failure_or_test_artifact", "failure.json" not in actual and not any("test" in n.lower() for n in actual))
    for name, digest in artifacts.items():
        if Path(name).name != name:
            raise ValueError("Artifact path is not a local run filename")
        check(rep + ":integrity:" + name, file_sha256(directory / name) == digest)
    traces = {}
    for name in ("sampling_trajectory.jsonl", "training_trajectory.jsonl"):
        rows = [json.loads(row) for row in (directory / name).read_text(encoding="utf-8").splitlines()]
        check(rep + ":ordered_full_trace:" + name, len(rows) == STEPS and
              [(r["optimizer_step"], r["epoch"], r["epoch_step"]) for r in rows] ==
              [(i, (i - 1) // 200 + 1, (i - 1) % 200 + 1) for i in range(1, STEPS + 1)])
        traces[name] = rows
    samples = traces["sampling_trajectory.jsonl"]
    training = traces["training_trajectory.jsonl"]
    labels_by_id = dict(zip(train.sample_ids, train.observed_labels))
    valid_samples = all(len(row["input_sample_ids"]) == len(row["observed_targets"]) == len(row["ce_mask"]) == 32
                        and row["observed_targets"] == [labels_by_id[sid] for sid in row["input_sample_ids"]]
                        and all(type(value) is bool for value in row["ce_mask"])
                        and row["ce_mask"] == [label >= 0 for label in row["observed_targets"]] for row in samples)
    check(rep + ":known_label_CE_targets_and_masks", valid_samples)
    if identity["method"] == "ce_known_label_balanced":
        check(rep + ":balanced_known_only", all(row["observed_targets"] == [0] * 16 + [1] * 16
              and row["input_order"] == "R16_then_K16" for row in samples))
    else:
        check(rep + ":winner_loser_input_contract", all(row["observed_targets"][:16] == [0] * 16
              and all(label in (-1, 1) for label in row["observed_targets"][16:])
              and row["input_order"] == "winners_then_losers" for row in samples))
    check(rep + ":finite_losses", all(np.isfinite([row["loss"], row["ce"], row["gradient_norm_before_clip"]]).all() for row in training))
    masked_key = "pseudo_rows" if is_a3 else "unlabeled_masked_rows"
    check(rep + ":exposure_accounting", len(samples) == len(training) and all(
          record["input_rows"] == 32 and record["CE_unmasked_rows"] == sum(sample["ce_mask"])
          and record[masked_key] == sum(label < 0 for label in sample["observed_targets"])
          for sample, record in zip(samples, training)))
    labels = torch.tensor(valid.observed_labels, dtype=torch.long)
    check(rep + ":validation_identity", context["validation_sample_ids"] == list(valid.sample_ids)
          and context["validation_labels_sha256"] == state_sha256(labels))
    metrics = []
    for epoch in range(1, EPOCHS + 1):
        logits = np.load(directory / f"epoch_{epoch}_validation_logits.npy", allow_pickle=False)
        metric = _read(directory / f"epoch_{epoch}_validation.json")
        check(rep + f":epoch_{epoch}_validation_metrics", metric == operating_metrics(labels.numpy(), probabilities(logits), .5))
        state = _read(directory / f"epoch_{epoch}_state.json")
        check(rep + f":epoch_{epoch}_updates", state["optimizer_steps"] == epoch * 200)
        if is_a3:
            mining = _read(directory / f"epoch_{epoch}_mining.json")
            projector = torch.load(directory / f"epoch_{epoch}_projector.pt", map_location="cpu", weights_only=True)
            scores = np.load(directory / f"epoch_{epoch}_mining_scores.npy", allow_pickle=False)
            check(rep + f":epoch_{epoch}_P_Q_score_bindings", mining["epoch"] == epoch and
                  mining["source_optimizer_steps"] == (epoch - 1) * 200 and mining["projection_source"] == "K_union_previous_Q"
                  and mining["projector_sha256"] == state["projector_sha256"] == state_sha256(projector)
                  and mining["Q_sha256"] == state["Q_sha256"]
                  and mining["Q_sha256"] == state_sha256(np.sort(np.asarray(mining["selected_ranked_indices"], dtype=np.int64)))
                  and mining["scores_sha256"] == state_sha256(scores)
                  and all(s["Q_sha256"] == mining["Q_sha256"] for s in samples[(epoch - 1) * 200:epoch * 200]))
        metrics.append(metric)
    selected = max(range(1, EPOCHS + 1), key=lambda e: metrics[e - 1]["macro_f1"])
    check(rep + ":earliest_best_epoch", complete["selected_epoch"] == selected)
    best_state = _read(directory / f"epoch_{selected}_state.json")
    saved = _read(directory / f"epoch_{selected}_best_saved.json")
    check(rep + ":saved_best_binding", saved["state"] == best_state and saved["sha256"] == file_sha256(directory / "best.pt"))
    checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    check(rep + ":best_checkpoint_identity", checkpoint["epoch"] == selected and checkpoint["state"] == best_state
          and state_sha256(checkpoint["model"]) == complete["best_model_sha256"] == best_state["model_sha256"])
    for key, field in (("optimizer", "optimizer_sha256"), ("RNG", "rng_sha256"), ("sampler", "sampler_sha256")):
        check(rep + ":checkpoint_content:" + key, state_sha256(checkpoint[key]) == best_state[field])
    if is_a3:
        check(rep + ":best_projector_content", state_sha256(checkpoint["projector"]) == best_state["projector_sha256"] == complete["best_projector_sha256"])
    del checkpoint
    check(rep + ":final_state_at_full_budget", _read(directory / "final_state.json") == _read(directory / "epoch_5_state.json"))
    restored = np.load(directory / "best_validation_logits.npy", allow_pickle=False)
    check(rep + ":restored_best_logits", np.array_equal(restored, np.load(directory / f"epoch_{selected}_validation_logits.npy", allow_pickle=False)))
    analysis = _read(directory / "validation_analysis.json")
    check(rep + ":frozen_threshold_analysis", analysis == validation_analysis(labels.numpy(), restored))
    threshold = _read(directory / "thresholds.json")
    check(rep + ":threshold_bindings", threshold["identity"] == identity and threshold["analysis"] == analysis
          and threshold["checkpoint_content_sha256"] == complete["best_model_sha256"]
          and threshold["checkpoint_file_sha256"] == file_sha256(directory / "best.pt")
          and threshold["validation_logits_sha256"] == file_sha256(directory / "best_validation_logits.npy")
          and threshold["validation_predictions_sha256"] == file_sha256(directory / "validation_predictions.csv")
          and threshold["validation_labels_sha256"] == state_sha256(labels)
          and threshold["run_config_sha256"] == file_sha256(directory / "run_config.json") and threshold["test_exported"] is False)
    sampling = _read(directory / "sampling_manifest.json")
    check(rep + ":sampling_seal", sampling["identity"] == identity and sampling["sealed"] is True
          and sampling["optimizer_steps"] == STEPS and sampling["sampling_trajectory_sha256"] == file_sha256(directory / "sampling_trajectory.jsonl"))
    initial_state = init["state_before_mining" if is_a3 else "state_before_training"]
    check(rep + ":initial_state_budget", initial_state["optimizer_steps"] == 0
          and initial_state["model_sha256"] == init["full_A3_model_sha256" if is_a3 else "full_CE_model_sha256"])
    check(rep + ":optimizer_settings", init["optimizer_defaults"]["lr"] == common["learning_rate"]
          and init["optimizer_defaults"]["weight_decay"] == common["weight_decay"])
    return {"config": config, "completion": complete, "initialization": init, "sampling_manifest": sampling}


def _equal_pair(pair, is_a3, records, check):
    directories = [pair / rep for rep in REPLICATES]
    names = ["initialization.json", "sampling_trajectory.jsonl", "training_trajectory.jsonl", "final_state.json", "validation_analysis.json"]
    for epoch in range(1, EPOCHS + 1):
        names.extend([f"epoch_{epoch}_state.json", f"epoch_{epoch}_validation.json"])
        if is_a3:
            names.append(f"epoch_{epoch}_mining.json")
    for name in names:
        check("exact_equal:" + name, file_sha256(directories[0] / name) == file_sha256(directories[1] / name))
    maximum = 0.0
    for name in [f"epoch_{e}_validation_logits.npy" for e in range(1, EPOCHS + 1)] + ["best_validation_logits.npy"]:
        first, second = [np.load(d / name, allow_pickle=False) for d in directories]
        same_shape = first.shape == second.shape
        finite = np.isfinite(first).all() and np.isfinite(second).all()
        check("all_logits:" + name, same_shape and finite and np.array_equal(first, second))
        if not same_shape or not finite:
            return None
        maximum = max(maximum, float(np.max(np.abs(first.astype(float) - second.astype(float)))))
    for key in (("selected_epoch", "best_model_sha256", "best_projector_sha256") if is_a3 else ("selected_epoch", "best_model_sha256")):
        check("same_" + key, records[0]["completion"][key] == records[1]["completion"][key])
    return maximum


def _report(pair, method, dataset, seed, checks, maximum, error=None):
    result = {"status": "PASS" if checks and all(row["passed"] for row in checks) and error is None else "FAIL",
              "stage": STAGE_ID, "method": method, "dataset": dataset, "seed": seed, "line": "A",
              "replicates": list(REPLICATES), "expected_steps_per_replicate": STEPS, "expected_epochs": EPOCHS,
              "execution_scope": "real_A3_GPU_gate" if method == "paper_spec_pdpl" else "real_CE_GPU_gate",
              "checks": checks, "max_abs_validation_logit_diff": maximum, "validation_only": True, "test_exported": False,
              "allowed_next_action": "STOP_ON_FAILURE_OTHERWISE_ONLY_CURRENT_AUTHORIZED_STAGE",
              "replicate_selection": "replicate_1_prespecified", "error": error}
    write_json(pair / "reproducibility_report.json", result)
    failures = [row["check"] for row in checks if not row["passed"]]
    with (pair / "reproducibility_report.md").open("x", encoding="utf-8") as stream:
        stream.write(f"# {method}: {dataset} / seed {seed} / protocol A\n\nStatus: **{result['status']}**.\n\n"
                     f"Two independent {STEPS}-step / {EPOCHS}-epoch runs; {len(checks)} checks.\n\n"
                     f"Maximum validation logit difference: {maximum}.\n\nFailed checks: {', '.join(failures) or 'none'}.\n\n"
                     f"Error: {error or 'none'}. Validation only; no test export or replicate selection.\n")
    return result


def compare_a3_pair(pair_dir, dataset, seed, runtime_manifest_sha256):
    api = _stage_api()
    pair = _location(api, pair_dir, "paper_spec_pdpl", dataset, seed)
    checks, records, configs = [], [], []
    check = lambda name, passed: checks.append({"check": name, "passed": bool(passed)})
    maximum, error = None, None
    try:
        config, _ = api.verify_runtime(runtime_manifest_sha256)
        data = _a3_data(api, dataset, seed)
        for rep in REPLICATES:
            identity = {"dataset": dataset, "seed": seed, "line": "A", "method": "paper_spec_pdpl", "replicate": rep}
            record = _replicate(pair / rep, identity, config["common_config"], data.train, data.valid, check)
            records.append(record)
            run = record["config"]; context = run["context"]; init = record["initialization"]
            check(rep + ":runtime_identity_anchor", context["stage"] == STAGE_ID and context["manifest_sha256"] == runtime_manifest_sha256
                  and context["identity"] == {k: v for k, v in identity.items() if k != "replicate"})
            check(rep + ":frozen_math_and_sources", run["paper_spec_math"] == config["paper_spec_math"]
                  and context["source_hashes"] == a3_source_hashes())
            check(rep + ":frozen_data_and_mask", context["data"] == data.provenance and context["test_files_opened"] == 0
                  and context["counts"] == {k: len(data.mask[k]["indices"]) for k in ("R", "K", "U")}
                  and record["sampling_manifest"]["mask_sha256"] == data.mask["mask_sha256"])
            check(rep + ":shared_private_initialization_protocol", init["protocol"]["shared_seed"] == seed
                  and init["protocol"]["private_fake_seed"] == seed and init["protocol"]["private_rng_isolated"] is True
                  and init["protocol"]["training_rng_restored_after_construction"] is True)
            check(rep + ":sampling_source_binding", record["sampling_manifest"]["source_hashes"] == context["source_hashes"]
                  and record["sampling_manifest"]["run_config_sha256"] == file_sha256(pair / rep / "run_config.json"))
            normalized = copy.deepcopy(run); normalized.pop("replicate"); configs.append(normalized)
        check("same_config_source_environment_inputs", configs[0] == configs[1])
        maximum = _equal_pair(pair, True, records, check)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        check("gate_exception", False)
    return _report(pair, "paper_spec_pdpl", dataset, seed, checks, maximum, error)


def compare_ce_pair(pair_dir, method, dataset, seed, job_dir, job_manifest_sha256):
    if method not in CE_METHODS:
        raise ValueError("CE gate only accepts the two frozen CE methods")
    api = _stage_api()
    pair = _location(api, pair_dir, method, dataset, seed)
    checks, records, configs, sources = [], [], [], []
    check = lambda name, passed: checks.append({"check": name, "passed": bool(passed)})
    maximum, error = None, None
    try:
        for rep in REPLICATES:
            manifest, descriptor = api.verify_job_manifest(job_dir, job_manifest_sha256, method, rep)
            check(rep + ":job_descriptor_identity", (descriptor["dataset"], descriptor["seed"], descriptor["line"]) == (dataset, seed, "A"))
            stage_config, _ = api.verify_runtime(manifest["runtime_manifest_sha256"], sources_only=True)
            inputs = load_inputs(job_dir, method, rep, descriptor)
            identity = {"dataset": dataset, "seed": seed, "line": "A", "method": method, "replicate": rep}
            record = _replicate(pair / rep, identity, stage_config["common_config"], inputs.train, inputs.valid, check)
            records.append(record)
            run = record["config"]; context = run["context"]; init = record["initialization"]
            source = context["sampling_source"]; sources.append(source)
            check(rep + ":runtime_and_job_anchor", context["stage_manifest_sha256"] == manifest["runtime_manifest_sha256"]
                  and context["job_manifest_sha256"] == job_manifest_sha256
                  and context["job_descriptor_sha256"] == file_sha256(Path(job_dir) / "job_descriptor.json")
                  and (context["dataset"], context["seed"]) == (dataset, seed))
            check(rep + ":immutable_source_binding", source == sampling_source(inputs.provenance, method, rep, seed)
                  and record["sampling_manifest"]["source"] == source)
            check(rep + ":frozen_input_and_initialization", context["mask_sha256"] == inputs.provenance["mask_sha256"] == descriptor["mask_sha256"]
                  and record["sampling_manifest"]["mask_sha256"] == descriptor["mask_sha256"]
                  and context["input_train_sha256"] == inputs.provenance["runtime_train_sha256"]
                  and context["input_validation_sha256"] == inputs.provenance["runtime_valid_sha256"]
                  and context["expected_A3_shared_initialization"] == init["shared_path_sha256"] == descriptor["shared_initialization_sha256"]
                  and init["shared_seed"] == seed and init["matches_A3_shared_initialization"] is True
                  and init["optimizer_defaults"] == inputs.provenance["optimizer_defaults"])
            if method == "ce_replay":
                check(rep + ":paired_A3_replay", source["replicate"] == rep and source["method"] == "paper_spec_pdpl"
                      and source["completed_A3_seal_verified"] is True
                      and source["trajectory_sha256"] == file_sha256(pair / rep / "sampling_trajectory.jsonl"))
            else:
                check(rep + ":independent_sampler_source", source == {"kind": "independent_balanced_known_labels", "seed": seed})
            audit = _read(pair / rep / "file_access_audit.json")
            expected_reads = {(Path(job_dir) / p).resolve().relative_to(api.ROOT.resolve()).as_posix()
                              for p in input_relative_paths(method, rep)}
            actual_reads = {p for p in audit["project_reads"] if "/inputs/" in p}
            check(rep + ":file_access_boundary", audit["read_allowlist_enforced"] is True and not audit["denied_accesses"]
                  and audit["test_files_read"] == 0 and actual_reads == expected_reads)
            normalized = copy.deepcopy(run); normalized.pop("identity"); normalized["context"].pop("sampling_source"); configs.append(normalized)
        check("same_config_environment_inputs", configs[0] == configs[1])
        if method == "ce_replay":
            check("paired_A3_trajectories_equal", sources[0]["trajectory_sha256"] == sources[1]["trajectory_sha256"])
        maximum = _equal_pair(pair, False, records, check)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        check("gate_exception", False)
    return _report(pair, method, dataset, seed, checks, maximum, error)
