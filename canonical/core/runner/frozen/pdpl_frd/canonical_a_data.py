"""Protocol A CE inputs with an externally sealed dataset/seed contract.

The earlier Amazon42 implementation remains immutable. Only job identity and
trust anchors vary here; view serialization, replay validation and sampler
draws retain the frozen implementations. No test split is opened.
"""
import json
from pathlib import Path

import numpy as np

from .canonical_data import canonical_bytes, sha256, prepare_canonical_data
from .canonical_ce_data import (
    CEInputs, METHODS, REPLICATES, BalancedKnownSampler as _OriginalBalancedKnownSampler,
    _read, _json, _safe, _write_once, _view_payload, _load_view,
    input_relative_paths, validate_replay_rows, replay_indices,
)


STAGE = "canonical_A_remaining_20260917"
DATASETS = ("amazon_cg_or", "bfrd_bengali")
SEEDS = (42, 2024, 2025)
_HASH_KEYS = ("mask_sha256", "shared_initialization_sha256",
              "completed_A3_evidence_seal_sha256", "source_runtime_manifest_sha256")
_SOURCE_FILES = ("sampling_manifest.json", "sampling_trajectory.jsonl", "completion.json",
                 "run_config.json", "initialization.json")


def validate_contract(contract):
    """The caller authenticates this descriptor against the external job seal."""
    if (contract.get("dataset") not in DATASETS or type(contract.get("seed")) is not int
            or contract["seed"] not in SEEDS or contract.get("line") != "A"):
        raise ValueError("Job contract is outside the frozen protocol A identities")
    stage = contract.get("source_stage")
    if stage not in (STAGE, "A3_amazon_seed42_full_repro_only"):
        raise ValueError("Unrecognized frozen A3 source stage")
    if stage == "A3_amazon_seed42_full_repro_only" and (contract["dataset"], contract["seed"]) != ("amazon_cg_or", 42):
        raise ValueError("Historical A3 stage only authenticates Amazon42")
    for key in _HASH_KEYS:
        value = contract.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Missing or invalid externally sealed hash: " + key)
    return contract


def _gate_source(source_root, contract):
    seal_payload = _read(source_root / "completed_a3_evidence_seal.json", contract["completed_A3_evidence_seal_sha256"])
    seal = json.loads(seal_payload)
    if seal["runtime_manifest_sha256"] != contract["source_runtime_manifest_sha256"]:
        raise ValueError("A3 runtime manifest differs from external job contract")
    runtime_payload = _read(source_root / "runtime_manifest.json", contract["source_runtime_manifest_sha256"])
    gate_payload = _read(source_root / "reproducibility_report.json", seal["gate_report_sha256"])
    _check_gate(seal, json.loads(gate_payload), contract)
    return seal, runtime_payload, gate_payload


def _check_gate(seal, gate, contract):
    if (seal.get("gate_status") != "PASS" or gate.get("status") != "PASS"
            or gate.get("expected_steps_per_replicate") != 1000 or gate.get("stage") != contract["source_stage"]
            or seal.get("test_exported") is not False or not gate.get("checks")
            or not all(row.get("passed") is True for row in gate["checks"])):
        raise ValueError("A3 source is not a complete passing frozen reproducibility gate")


def _verify_source(source_dir, replicate, seal, train, original_indices, contract):
    directory = Path(source_dir)
    if directory.name != replicate or replicate not in REPLICATES:
        raise ValueError("A2 must consume its corresponding A3 replicate")
    entries = {row["path"]: row for row in seal["files"]}
    if len(entries) != len(seal["files"]):
        raise ValueError("Duplicate paths in sealed A3 evidence")
    payloads = {}
    for name in _SOURCE_FILES:
        entry = entries[replicate + "/" + name]
        payloads[name] = _read(directory / name, entry["sha256"])
        if len(payloads[name]) != entry["bytes"]:
            raise ValueError("A3 sealed source length mismatch")
    manifest, completion, config, initialization = (json.loads(payloads[name]) for name in
            ("sampling_manifest.json", "completion.json", "run_config.json", "initialization.json"))
    identity = {"dataset": contract["dataset"], "seed": contract["seed"], "line": "A",
                "method": "paper_spec_pdpl", "replicate": replicate}
    if (manifest["identity"] != identity or completion["identity"] != identity or config["replicate"] != replicate
            or manifest["sealed"] is not True or manifest["optimizer_steps"] != 1000 or completion["optimizer_steps"] != 1000
            or completion["test_exported"] is not False
            or config["context"].get("stage") != contract["source_stage"]
            or config["context"]["manifest_sha256"] != contract["source_runtime_manifest_sha256"]
            or manifest["mask_sha256"] != contract["mask_sha256"]
            or config["context"]["data"]["mask_sha256"] != contract["mask_sha256"]
            or initialization["shared_path_sha256"] != contract["shared_initialization_sha256"]):
        raise ValueError("Sealed A3 identity/config/init/mask/budget differs from external contract")
    for name, payload in payloads.items():
        if name != "completion.json" and completion["artifacts"][name] != sha256(payload):
            raise ValueError("A3 completion binding mismatch: " + name)
    if (manifest["sampling_trajectory_sha256"] != sha256(payloads["sampling_trajectory.jsonl"])
            or manifest["run_config_sha256"] != sha256(payloads["run_config.json"])):
        raise ValueError("A3 manifest trace/config binding mismatch")
    rows = validate_replay_rows([json.loads(line) for line in payloads["sampling_trajectory.jsonl"].splitlines()], train, original_indices)
    return rows, payloads, config, initialization


def prepare_inputs(project_root, job_dir, dataset, seed, a3_pair_dir, a3_evidence_seal_path, a3_runtime_manifest_path):
    """Prepare under the externally authenticated job_descriptor.json, once."""
    root, job, a3 = Path(project_root), Path(job_dir), Path(a3_pair_dir)
    contract = validate_contract(_json(job / "job_descriptor.json"))
    if (dataset, seed) != (contract["dataset"], contract["seed"]):
        raise ValueError("Preparation arguments differ from the external job descriptor")
    seal_payload = _read(a3_evidence_seal_path, contract["completed_A3_evidence_seal_sha256"])
    seal = json.loads(seal_payload)
    if seal["runtime_manifest_sha256"] != contract["source_runtime_manifest_sha256"]:
        raise ValueError("Runtime manifest differs from the external job descriptor")
    runtime_payload = _read(a3_runtime_manifest_path, contract["source_runtime_manifest_sha256"])
    gate_payload = _read(a3 / "reproducibility_report.json", seal["gate_report_sha256"])
    _check_gate(seal, json.loads(gate_payload), contract)
    runtime = json.loads(runtime_payload)
    bound = {entry["path"]: entry for entry in runtime["files"]}
    mask_relative = contract.get("mask_path", f"experiments/canonical_original_v1/masks/A/{dataset}/seed_{seed}.json")
    registry_relative = "experiments/canonical_original_v1/protocol_registry.json"
    data_manifest_relative = "experiments/canonical_original_v1/data_manifest.json"
    for relative in ("original_pdpl_spec.md", registry_relative, data_manifest_relative, mask_relative):
        _read(_safe(root, relative), bound[relative]["sha256"])
    # Existing mask required; prepare_canonical_data only verifies its exact value.
    mask_path = _safe(root, mask_relative)
    if not mask_path.is_file():
        raise ValueError("Frozen job mask must already exist; CE preparation cannot create one")
    data = prepare_canonical_data(root / "data/revision_clean", dataset, seed, "A", mask_path,
                                  root / data_manifest_relative, root / registry_relative)
    if data.mask["mask_sha256"] != contract["mask_sha256"]:
        raise ValueError("Known-label mask differs from the external job descriptor")
    original_indices = tuple(range(len(data.train)))
    verified = {rep: _verify_source(a3 / rep, rep, seal, data.train, original_indices, contract) for rep in REPLICATES}
    registry = _json(root / registry_relative)
    for _, _, config, initialization in verified.values():
        if (config["context"]["data"] != data.provenance or config["common"] != registry["common_config"]
                or config["paper_spec_math"] != registry["paper_spec_math"]):
            raise ValueError("Prepared inputs/specification no longer match the sealed A3 configuration")
        if initialization["protocol"]["shared_seed"] != seed:
            raise ValueError("A3 shared initialization seed differs from the frozen job seed")
    common_provenance = {"stage": STAGE, "dataset": dataset, "seed": seed, "line": "A", "source_stage": contract["source_stage"],
        "mask_sha256": contract["mask_sha256"], "mask_file_sha256": data.provenance["mask_file_sha256"],
        "input_files": data.provenance["input_files"], "shared_initialization_sha256": contract["shared_initialization_sha256"],
        "initialization_protocol": verified["replicate_1"][3]["protocol"],
        "optimizer_defaults": verified["replicate_1"][3]["optimizer_defaults"],
        "common_config": registry["common_config"], "evaluation": registry["evaluation"],
        "frozen_registry_sha256": data.provenance["protocol_registry_sha256"], "test_files_read": 0}
    inputs = job / "inputs"
    valid_entry = _write_once(inputs / "validation.jsonl", _view_payload(data.valid, range(len(data.valid))))
    valid_entry["path"] = "validation.jsonl"
    known_indices = [i for i, label in enumerate(data.train.observed_labels) if label >= 0]
    known_entry = _write_once(inputs / "a1/known_train.jsonl", _view_payload(data.train, known_indices))
    known_entry["path"] = "a1/known_train.jsonl"
    a1 = {"method": METHODS[0], "train": known_entry, "valid": valid_entry,
        "provenance": {**common_provenance, "training_input": "frozen_R_union_K_only", "R_rows": len(data.train.known_real_indices()),
        "K_rows": len(data.train.known_fake_indices()), "known_original_indices_sha256": sha256(canonical_bytes(known_indices)),
        "known_sample_ids_sha256": sha256(canonical_bytes([data.train.sample_ids[i] for i in known_indices])),
        "runtime_reads_U": False, "runtime_reads_A3_trajectory": False}}
    _write_once(inputs / "a1/manifest.json", canonical_bytes(a1) + b"\n")
    observed_entry = _write_once(inputs / "a2/observed_train.jsonl", _view_payload(data.train, original_indices))
    observed_entry["path"] = "a2/observed_train.jsonl"
    for name, payload in (("completed_a3_evidence_seal.json", seal_payload), ("runtime_manifest.json", runtime_payload),
                          ("reproducibility_report.json", gate_payload)):
        _write_once(inputs / "a2/source" / name, payload)
    for replicate in REPLICATES:
        rows, payloads, _, _ = verified[replicate]
        for name, payload in payloads.items():
            _write_once(inputs / "a2/source" / replicate / name, payload)
        provenance = {**common_provenance, "training_input": "full_observed_view_hidden_labels_removed", "source_replicate": replicate,
            "source_identity": json.loads(payloads["sampling_manifest.json"])["identity"],
            "completed_a3_evidence_seal_sha256": contract["completed_A3_evidence_seal_sha256"],
            "source_sampling_trajectory_sha256": sha256(payloads["sampling_trajectory.jsonl"]),
            "source_runtime_manifest_sha256": contract["source_runtime_manifest_sha256"],
            "source_gate_report_sha256": seal["gate_report_sha256"], "replay_verified_steps": len(rows),
            "regenerated_trajectory": False, "pseudo_labels_remain_minus_one": True}
        manifest = {"method": METHODS[1], "replicate": replicate, "train": observed_entry, "valid": valid_entry, "provenance": provenance}
        _write_once(inputs / "a2" / replicate / "manifest.json", canonical_bytes(manifest) + b"\n")
    report = {"stage": STAGE, "dataset": dataset, "seed": seed, "line": "A", "source_gate": "PASS",
              "known_train_rows": len(known_indices), "observed_train_rows": len(data.train), "valid_rows": len(data.valid),
              "mask_sha256": contract["mask_sha256"], "shared_initialization_sha256": contract["shared_initialization_sha256"],
              "replay_steps_per_replicate": 1000, "test_files_read": 0, "runtime_inputs_separated_by_method": True}
    _write_once(inputs / "preparation_report.json", canonical_bytes(report) + b"\n")
    return report


def load_inputs(job_dir, method, replicate, contract):
    validate_contract(contract)
    allowed = input_relative_paths(method, replicate)
    inputs = Path(job_dir) / "inputs"
    manifest = _json(inputs / ("a1/manifest.json" if method == METHODS[0] else f"a2/{replicate}/manifest.json"))
    provenance = manifest["provenance"]
    if manifest["method"] != method:
        raise ValueError("CE method differs from its prepared manifest")
    for key in ("dataset", "seed", "line", "mask_sha256", "shared_initialization_sha256"):
        if provenance[key] != contract[key]:
            raise ValueError("Frozen CE input differs from external job contract: " + key)
    permitted_stages = [STAGE]
    if contract["source_stage"] == "A3_amazon_seed42_full_repro_only":
        permitted_stages.append("canonical_ce_controls_20260917")
    if (provenance.get("stage") not in permitted_stages
            or provenance.get("source_stage", contract["source_stage"]) != contract["source_stage"]):
        raise ValueError("Prepared CE inputs have an incompatible frozen stage")
    expected_train_path = "a1/known_train.jsonl" if method == METHODS[0] else "a2/observed_train.jsonl"
    if manifest["train"]["path"] != expected_train_path or manifest["valid"]["path"] != "validation.jsonl":
        raise ValueError("CE method input access boundary violation")
    train, indices = _load_view(_read(_safe(inputs, expected_train_path), manifest["train"]["sha256"]), method == METHODS[0])
    valid, _ = _load_view(_read(inputs / "validation.jsonl", manifest["valid"]["sha256"]), True)
    provenance = {**provenance, "runtime_train_sha256": manifest["train"]["sha256"], "runtime_valid_sha256": manifest["valid"]["sha256"],
                  "actual_input_files": [{"path": relative, "sha256": sha256(_read(_safe(job_dir, relative)))} for relative in allowed]}
    if method == METHODS[0]:
        if (sha256(canonical_bytes(indices)) != provenance["known_original_indices_sha256"]
                or sha256(canonical_bytes(train.sample_ids)) != provenance["known_sample_ids_sha256"]):
            raise ValueError("A1 known-only ID/order binding mismatch")
        return CEInputs(train, valid, provenance, None, indices)
    if manifest.get("replicate") != replicate or provenance.get("source_replicate") != replicate:
        raise ValueError("Cross-replicate A3 replay is forbidden")
    source = inputs / "a2/source"
    seal, _, _ = _gate_source(source, contract)
    rows, payloads, _, _ = _verify_source(source / replicate, replicate, seal, train, indices, contract)
    if (provenance["source_sampling_trajectory_sha256"] != sha256(payloads["sampling_trajectory.jsonl"])
            or provenance["completed_a3_evidence_seal_sha256"] != contract["completed_A3_evidence_seal_sha256"]
            or provenance["source_runtime_manifest_sha256"] != contract["source_runtime_manifest_sha256"]
            or provenance["source_gate_report_sha256"] != seal["gate_report_sha256"]):
        raise ValueError("A2 provenance differs from the externally anchored A3 evidence")
    return CEInputs(train, valid, provenance, rows, indices)


class BalancedKnownSampler(_OriginalBalancedKnownSampler):
    """Only seed identity is generalized; all sampler methods are inherited."""
    def __init__(self, train, seed):
        if type(seed) is not int or seed not in SEEDS or train.unlabeled_indices().size:
            raise ValueError("A1 requires a frozen seed and a known-only view")
        self.real, self.fake = train.known_real_indices(), train.known_fake_indices()
        if not len(self.real) or not len(self.fake):
            raise ValueError("Balanced CE requires both observed classes")
        self.rng, self.seed, self.steps = np.random.RandomState(seed), int(seed), 0
