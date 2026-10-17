"""Isolated known-only CE inputs and immutable, replicate-specific A3 replay.

Only prepare_inputs may open the original training CSV/mask. A1 runtime opens
three files: its own manifest, its known-only view and the validation view.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .canonical_data import ObservedDataset, canonical_bytes, sha256, prepare_canonical_data


METHODS = ("ce_known_label_balanced", "ce_replay")
REPLICATES = ("replicate_1", "replicate_2")
STAGE = "canonical_ce_controls_20260917"
COMPLETED_A3_SEAL_SHA256 = "21e06222b46e3c5b0b49af1ae7016a929d179d9b073052ec1235881e68c9a3a4"
FROZEN_MASK_SHA256 = "7bcc6746832b913adee86c304ac5d9bcfb1640676c795607f0573f4cdc7b80bf"
SHARED_INITIALIZATION_SHA256 = "81de7ca12b4e2dbb76f6b783ee345da02f57344e0929e0ecc5c9cda64f234716"


@dataclass(frozen=True)
class CEInputs:
    train: ObservedDataset
    valid: ObservedDataset
    provenance: dict
    source_trace: object
    original_indices: tuple


def _read(path, expected=None):
    payload = Path(path).read_bytes()
    if expected is not None and sha256(payload) != expected:
        raise ValueError("Input hash mismatch: " + str(path))
    return payload


def _json(path, expected=None):
    return json.loads(_read(path, expected))


def _safe(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Input path escapes its dedicated root")
    return path


def _write_once(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Refusing to overwrite differing frozen input: " + str(path))
    else:
        with path.open("xb") as stream:
            stream.write(payload)
    return {"sha256": sha256(payload), "bytes": len(payload)}


def _view_payload(view, indices):
    return b"".join(canonical_bytes({"original_row_index": int(index),
        "sample_id": view.sample_ids[index], "text": view.texts[index],
        "observed_label": int(view.observed_labels[index])}) + b"\n" for index in indices)


def _load_view(payload, known_only=False):
    rows = [json.loads(line) for line in payload.splitlines()]
    fields = {"original_row_index", "sample_id", "text", "observed_label"}
    if not rows or any(set(row) != fields for row in rows):
        raise ValueError("Prepared observed-view schema mismatch")
    indices = tuple(row["original_row_index"] for row in rows)
    if any(type(index) is not int or index < 0 for index in indices) or list(indices) != sorted(set(indices)):
        raise ValueError("Prepared rows must preserve unique original row order")
    labels = tuple(row["observed_label"] for row in rows)
    if known_only and any(label not in (0, 1) for label in labels):
        raise ValueError("Known-only view contains unlabeled rows")
    if any(type(row["text"]) is not str for row in rows):
        raise ValueError("Prepared review text must be a string")
    view = ObservedDataset(tuple(row["sample_id"] for row in rows), tuple(row["text"] for row in rows),
                           tuple(("unused_by_CE",) for row in rows), labels)
    return view, indices


def replay_indices(row, train):
    mapping = {sample_id: i for i, sample_id in enumerate(train.sample_ids)}
    try:
        return np.asarray([mapping[sample_id] for sample_id in row["input_sample_ids"]], dtype=np.int64)
    except KeyError as exc:
        raise ValueError("Replay contains an ID outside frozen observed input") from exc


def validate_replay_rows(rows, train, original_indices):
    if len(rows) != 1000:
        raise ValueError("Replay requires exactly 1000 frozen optimizer steps")
    mapping = {sample_id: i for i, sample_id in enumerate(train.sample_ids)}
    for step, row in enumerate(rows, 1):
        if (row.get("optimizer_step") != step or row.get("epoch") != (step - 1) // 200 + 1
                or row.get("epoch_step") != (step - 1) % 200 + 1 or row.get("input_order") != "winners_then_losers"):
            raise ValueError("Replay step/order/epoch mismatch")
        ids, targets, mask = row.get("input_sample_ids", []), row.get("observed_targets", []), row.get("ce_mask", [])
        if len(ids) != 32 or len(targets) != 32 or len(mask) != 32:
            raise ValueError("Replay must contain 32 ordered rows per step")
        try:
            indices = [mapping[sample_id] for sample_id in ids]
        except KeyError as exc:
            raise ValueError("Replay input ID not present in frozen observed map") from exc
        if (targets != [train.observed_labels[i] for i in indices] or mask != [target >= 0 for target in targets]
                or any(type(value) is not bool for value in mask) or targets[:16] != [0] * 16
                or any(target not in (-1, 1) for target in targets[16:])):
            raise ValueError("Replay CE targets/mask differ from frozen observed labels")
        if (row.get("winner_indices") != [original_indices[i] for i in indices[:16]]
                or row.get("loser_indices") != [original_indices[i] for i in indices[16:]]):
            raise ValueError("Replay original row indices disagree with ordered sample IDs")
    return rows


def _verify_source(source_dir, replicate, seal, runtime_manifest_hash, train, original_indices, mask_sha):
    directory = Path(source_dir)
    if directory.name != replicate or replicate not in REPLICATES:
        raise ValueError("A2 must consume only its same-replicate A3 source")
    entries = {row["path"]: row for row in seal["files"]}
    payloads = {}
    for name in ("sampling_manifest.json", "sampling_trajectory.jsonl", "completion.json", "run_config.json", "initialization.json"):
        entry = entries[replicate + "/" + name]
        payloads[name] = _read(directory / name, entry["sha256"])
        if len(payloads[name]) != entry["bytes"]:
            raise ValueError("A3 sealed source length mismatch")
    manifest, completion, config, initialization = (json.loads(payloads[name]) for name in
            ("sampling_manifest.json", "completion.json", "run_config.json", "initialization.json"))
    identity = {"dataset": "amazon_cg_or", "seed": 42, "line": "A", "method": "paper_spec_pdpl", "replicate": replicate}
    if (manifest["identity"] != identity or completion["identity"] != identity or config["replicate"] != replicate
            or manifest["sealed"] is not True or manifest["optimizer_steps"] != 1000 or completion["optimizer_steps"] != 1000
            or completion["test_exported"] is not False or config["context"]["manifest_sha256"] != runtime_manifest_hash
            or manifest["mask_sha256"] != mask_sha or config["context"]["data"]["mask_sha256"] != mask_sha
            or initialization["shared_path_sha256"] != SHARED_INITIALIZATION_SHA256):
        raise ValueError("Sealed A3 identity/config/init/mask/budget mismatch")
    for name, payload in payloads.items():
        if name != "completion.json" and completion["artifacts"][name] != sha256(payload):
            raise ValueError("A3 completion binding mismatch: " + name)
    if (manifest["sampling_trajectory_sha256"] != sha256(payloads["sampling_trajectory.jsonl"])
            or manifest["run_config_sha256"] != sha256(payloads["run_config.json"])):
        raise ValueError("A3 manifest trace/config binding mismatch")
    rows = validate_replay_rows([json.loads(line) for line in payloads["sampling_trajectory.jsonl"].splitlines()], train, original_indices)
    return rows, payloads, config, initialization


def prepare_inputs(project_root, stage_dir, a3_pair_dir=None):
    """Separate preparation boundary; never called by a CE training loader."""
    root, stage = Path(project_root), Path(stage_dir)
    a3 = Path(a3_pair_dir) if a3_pair_dir else root / "results/canonical_original_v1/r2_controls_threshold_ap/A/amazon_cg_or/seed_42/paper_spec_pdpl"
    seal_path = root / "results/canonical_original_v1_preparation/completed_a3_gate_evidence_seal_20260916.json"
    seal_payload = _read(seal_path, COMPLETED_A3_SEAL_SHA256)
    seal = json.loads(seal_payload)
    runtime_path = root / "experiments/canonical_original_v1/canonical_runner_manifest.json"
    runtime_payload = _read(runtime_path, seal["runtime_manifest_sha256"])
    runtime = json.loads(runtime_payload)
    bound = {entry["path"]: entry for entry in runtime["files"]}
    # Runtime manifest itself is bound to the previously completed GPU evidence.
    for name in ("original_pdpl_spec.md", "experiments/canonical_original_v1/protocol_registry.json",
                 "experiments/canonical_original_v1/data_manifest.json", "experiments/canonical_original_v1/masks/A/amazon_cg_or/seed_42.json"):
        _read(root / name, bound[name]["sha256"])
    gate_payload = _read(a3 / "reproducibility_report.json", seal["gate_report_sha256"])
    gate = json.loads(gate_payload)
    if (seal["gate_status"] != "PASS" or gate["status"] != "PASS" or gate["expected_steps_per_replicate"] != 1000
            or gate["stage"] != "A3_amazon_seed42_full_repro_only" or seal["test_exported"] is not False):
        raise ValueError("Completed A3 reproducibility gate is not the approved full gate")
    data = prepare_canonical_data(root / "data/revision_clean", "amazon_cg_or", 42, "A",
        root / "experiments/canonical_original_v1/masks/A/amazon_cg_or/seed_42.json",
        root / "experiments/canonical_original_v1/data_manifest.json", root / "experiments/canonical_original_v1/protocol_registry.json")
    if data.mask["mask_sha256"] != FROZEN_MASK_SHA256:
        raise ValueError("Known-label mask differs from the completed A3 mask")
    original_indices = tuple(range(len(data.train)))
    verified = {rep: _verify_source(a3 / rep, rep, seal, seal["runtime_manifest_sha256"], data.train, original_indices, FROZEN_MASK_SHA256)
                for rep in REPLICATES}
    configs = [verified[rep][2] for rep in REPLICATES]
    if (configs[0]["common"] != configs[1]["common"] or configs[0]["context"]["data"] != data.provenance
            or configs[1]["context"]["data"] != data.provenance):
        raise ValueError("Frozen preparation no longer matches the completed A3 run config")
    registry = _json(root / "experiments/canonical_original_v1/protocol_registry.json")
    if configs[0]["common"] != registry["common_config"] or configs[0]["paper_spec_math"] != registry["paper_spec_math"]:
        raise ValueError("A3 frozen specification differs from the controls' source specification")
    common_provenance = {"stage": STAGE, "dataset": "amazon_cg_or", "seed": 42, "line": "A", "mask_sha256": FROZEN_MASK_SHA256,
        "mask_file_sha256": data.provenance["mask_file_sha256"], "input_files": data.provenance["input_files"],
        "shared_initialization_sha256": SHARED_INITIALIZATION_SHA256,
        "initialization_protocol": verified["replicate_1"][3]["protocol"],
        "optimizer_defaults": verified["replicate_1"][3]["optimizer_defaults"],
        "common_config": registry["common_config"], "evaluation": registry["evaluation"],
        "frozen_registry_sha256": data.provenance["protocol_registry_sha256"], "test_files_read": 0}
    inputs = stage / "inputs"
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
        rows, payloads, config, initialization = verified[replicate]
        for name, payload in payloads.items():
            _write_once(inputs / "a2/source" / replicate / name, payload)
        provenance = {**common_provenance, "training_input": "full_observed_view_hidden_labels_removed", "source_replicate": replicate,
            "source_identity": json.loads(payloads["sampling_manifest.json"])["identity"],
            "completed_a3_evidence_seal_sha256": COMPLETED_A3_SEAL_SHA256,
            "source_sampling_trajectory_sha256": sha256(payloads["sampling_trajectory.jsonl"]),
            "source_runtime_manifest_sha256": seal["runtime_manifest_sha256"], "source_gate_report_sha256": seal["gate_report_sha256"],
            "replay_verified_steps": len(rows), "regenerated_trajectory": False, "pseudo_labels_remain_minus_one": True}
        manifest = {"method": METHODS[1], "replicate": replicate, "train": observed_entry, "valid": valid_entry, "provenance": provenance}
        _write_once(inputs / "a2" / replicate / "manifest.json", canonical_bytes(manifest) + b"\n")
    report = {"stage": STAGE, "source_gate": "PASS", "known_train_rows": len(known_indices), "observed_train_rows": len(data.train),
              "valid_rows": len(data.valid), "mask_sha256": FROZEN_MASK_SHA256, "shared_initialization_sha256": SHARED_INITIALIZATION_SHA256,
              "replay_steps_per_replicate": 1000, "test_files_read": 0, "runtime_inputs_separated_by_method": True}
    _write_once(inputs / "preparation_report.json", canonical_bytes(report) + b"\n")
    return report


def input_relative_paths(method, replicate):
    """Exact stage-relative worker allowlist, without opening any file."""
    if method not in METHODS or replicate not in REPLICATES:
        raise ValueError("Only A1/A2 Amazon42 and replicate_1/2 are authorized")
    if method == METHODS[0]:
        return ("inputs/a1/manifest.json", "inputs/a1/known_train.jsonl", "inputs/validation.jsonl")
    return (f"inputs/a2/{replicate}/manifest.json", "inputs/a2/observed_train.jsonl", "inputs/validation.jsonl",
            "inputs/a2/source/completed_a3_evidence_seal.json", "inputs/a2/source/runtime_manifest.json",
            "inputs/a2/source/reproducibility_report.json") + tuple("inputs/a2/source/" + replicate + "/" + name for name in
            ("sampling_manifest.json", "sampling_trajectory.jsonl", "completion.json", "run_config.json", "initialization.json"))


def load_inputs(stage_dir, method, replicate):
    allowed = input_relative_paths(method, replicate)
    inputs = Path(stage_dir) / "inputs"
    manifest_path = inputs / ("a1/manifest.json" if method == METHODS[0] else f"a2/{replicate}/manifest.json")
    manifest = _json(manifest_path)
    provenance = manifest["provenance"]
    if (manifest["method"] != method or provenance["stage"] != STAGE or provenance["dataset"] != "amazon_cg_or"
            or provenance["seed"] != 42 or provenance["line"] != "A" or provenance["mask_sha256"] != FROZEN_MASK_SHA256
            or provenance["shared_initialization_sha256"] != SHARED_INITIALIZATION_SHA256):
        raise ValueError("Frozen CE input identity mismatch")
    expected_train_path = "a1/known_train.jsonl" if method == METHODS[0] else "a2/observed_train.jsonl"
    if manifest["train"]["path"] != expected_train_path or manifest["valid"]["path"] != "validation.jsonl":
        raise ValueError("CE method input access boundary violation")
    train, indices = _load_view(_read(_safe(inputs, expected_train_path), manifest["train"]["sha256"]), method == METHODS[0])
    valid, _ = _load_view(_read(inputs / "validation.jsonl", manifest["valid"]["sha256"]), True)
    provenance = {**provenance, "runtime_train_sha256": manifest["train"]["sha256"], "runtime_valid_sha256": manifest["valid"]["sha256"],
                  "actual_input_files": [{"path": relative, "sha256": sha256(_read(_safe(stage_dir, relative)))} for relative in allowed]}
    if method == METHODS[0]:
        if (sha256(canonical_bytes(indices)) != provenance["known_original_indices_sha256"]
                or sha256(canonical_bytes(train.sample_ids)) != provenance["known_sample_ids_sha256"]):
            raise ValueError("A1 known-only ID/order binding mismatch")
        return CEInputs(train, valid, provenance, None, indices)
    if manifest.get("replicate") != replicate or provenance.get("source_replicate") != replicate:
        raise ValueError("Cross-replicate A3 replay is forbidden")
    source_root = inputs / "a2/source"
    seal = _json(source_root / "completed_a3_evidence_seal.json", COMPLETED_A3_SEAL_SHA256)
    gate = _json(source_root / "reproducibility_report.json", seal["gate_report_sha256"])
    _read(source_root / "runtime_manifest.json", seal["runtime_manifest_sha256"])
    if gate["status"] != "PASS" or gate["expected_steps_per_replicate"] != 1000 or gate["stage"] != "A3_amazon_seed42_full_repro_only":
        raise ValueError("A3 source gate mismatch")
    rows, _, _, _ = _verify_source(source_root / replicate, replicate, seal, seal["runtime_manifest_sha256"], train, indices, FROZEN_MASK_SHA256)
    if provenance["source_sampling_trajectory_sha256"] != sha256(_read(source_root / replicate / "sampling_trajectory.jsonl")):
        raise ValueError("A2 provenance trajectory binding mismatch")
    return CEInputs(train, valid, provenance, rows, indices)


class BalancedKnownSampler:
    """Frozen independent 16R+16K replacement sampling; RNG never resets per epoch."""
    def __init__(self, train, seed=42):
        if seed != 42 or train.unlabeled_indices().size:
            raise ValueError("Current A1 sampler requires seed42 and a known-only view")
        self.real, self.fake = train.known_real_indices(), train.known_fake_indices()
        if not len(self.real) or not len(self.fake):
            raise ValueError("Balanced CE requires both observed classes")
        self.rng, self.seed, self.steps = np.random.RandomState(seed), int(seed), 0

    def sample(self):
        result = np.concatenate((self.rng.choice(self.real, 16, replace=True), self.rng.choice(self.fake, 16, replace=True)))
        self.steps += 1
        return result.astype(np.int64)

    def state_dict(self):
        name, values, position, has_gauss, cached = self.rng.get_state()
        return {"sampler": "known_label_balanced_continuous_RandomState_v1", "seed": self.seed, "steps": self.steps,
                "rng_state": [name, values.tolist(), position, has_gauss, cached]}

    def load_state_dict(self, state):
        if state["sampler"] != "known_label_balanced_continuous_RandomState_v1" or state["seed"] != self.seed:
            raise ValueError("Balanced sampler state identity mismatch")
        name, values, position, has_gauss, cached = state["rng_state"]
        self.rng.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gauss, cached))
        self.steps = int(state["steps"])
