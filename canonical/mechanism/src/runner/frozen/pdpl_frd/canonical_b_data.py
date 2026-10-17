"""Frozen mixed-pool B views; true unlabeled targets stay in a local vault."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .canonical_data import ObservedDataset, canonical_bytes, sha256, prepare_canonical_data, _read_frozen_split
from .canonical_ce_data import _read, _json, _safe, _write_once, _view_payload, _load_view
from .canonical_a_data import BalancedKnownSampler

STAGE = "canonical_B_mixed_20260917"
DATASETS = ("amazon_cg_or", "bfrd_bengali")
SEEDS = (42, 2024, 2025)
METHODS = ("ce_known_label_balanced", "paper_spec_pdpl")
REPLICATES = ("replicate_1", "replicate_2")


@dataclass(frozen=True)
class BInputs:
    train: ObservedDataset
    valid: ObservedDataset
    mask: dict
    provenance: dict
    original_indices: tuple
    source_trace: object = None


def validate_descriptor(descriptor):
    if (descriptor.get("dataset") not in DATASETS or type(descriptor.get("seed")) is not int
            or descriptor["seed"] not in SEEDS or descriptor.get("line") != "B"
            or descriptor.get("source_stage") != STAGE):
        raise ValueError("Outside the six frozen mixed-pool B identities")
    for key in ("mask_sha256", "shared_initialization_sha256", "source_A_evidence_seal_sha256"):
        digest = descriptor.get(key)
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Missing externally sealed descriptor hash: " + key)
    return descriptor


def input_relative_paths(method, replicate):
    if method not in METHODS or replicate not in REPLICATES:
        raise ValueError("Only B1/B2 and two independent replicates are authorized")
    branch = "b1" if method == METHODS[0] else "b2"
    train = "known_train" if branch == "b1" else "observed_train"
    return (f"inputs/{branch}/manifest.json", f"inputs/{branch}/{train}.jsonl", "inputs/validation.jsonl")


def _pdpl_view_payload(view):
    return b"".join(canonical_bytes({"original_row_index": i, "sample_id": view.sample_ids[i],
        "text": view.texts[i], "observed_label": int(view.observed_labels[i]),
        "group_key": list(view.group_keys[i])}) + b"\n" for i in range(len(view)))


def _load_pdpl_view(payload):
    rows = [json.loads(line) for line in payload.splitlines()]
    fields = {"original_row_index", "sample_id", "text", "observed_label", "group_key"}
    if not rows or any(set(row) != fields for row in rows):
        raise ValueError("B2 observed-only view schema mismatch")
    indices = tuple(row["original_row_index"] for row in rows)
    if indices != tuple(range(len(rows))) or any(type(i) is not int for i in indices):
        raise ValueError("B2 must retain the complete original training row order")
    if any(not isinstance(row["text"], str) or not isinstance(row["group_key"], list)
           or not row["group_key"] or type(row["observed_label"]) is not int for row in rows):
        raise ValueError("B2 prepared field type mismatch")
    view = ObservedDataset(tuple(row["sample_id"] for row in rows), tuple(row["text"] for row in rows),
                           tuple(tuple(row["group_key"]) for row in rows), tuple(row["observed_label"] for row in rows))
    return view, indices


def _validate_public_mask(train, mask, descriptor):
    allowed = {"dataset", "seed", "line", "protocol", "mask_sha256", "R", "K", "U", "observed_labels"}
    if set(mask) != allowed:
        raise ValueError("Unexpected fields in B2 public mask")
    for key in ("dataset", "seed", "line", "mask_sha256"):
        if mask[key] != descriptor[key]:
            raise ValueError("B2 public mask identity differs from descriptor")
    if mask["protocol"] != "B_paper_spec_mixed20_v1" or mask["observed_labels"] != list(train.observed_labels):
        raise ValueError("B2 public observed-label mask mismatch")
    for name, label in (("R", 0), ("K", 1), ("U", -1)):
        expected = [i for i, value in enumerate(train.observed_labels) if value == label]
        if mask[name] != {"indices": expected}:
            raise ValueError("B2 public R/K/U membership mismatch")


def prepare_inputs(project_root, job_dir, dataset, seed, shared_initialization_sha256, source_A_evidence_seal_sha256):
    """Local preparation only; caller authenticates the two A evidence hashes."""
    root, job = Path(project_root), Path(job_dir)
    frozen = root / "experiments/canonical_original_v1"
    if dataset not in DATASETS or type(seed) is not int or seed not in SEEDS:
        raise ValueError("Unsupported mixed-pool identity")
    registry = _json(frozen / "protocol_registry.json")
    if (registry["lines"]["B"]["genuine_observed_fraction"], registry["lines"]["B"]["fake_observed_fraction"]) != (.2, .2):
        raise ValueError("B fractions differ from frozen 20/20 definition")
    data = prepare_canonical_data(root / "data/revision_clean", dataset, seed, "B",
        frozen / f"masks/B/{dataset}/seed_{seed}.json", frozen / "data_manifest.json", frozen / "protocol_registry.json")
    a_mask = _json(frozen / f"masks/A/{dataset}/seed_{seed}.json")
    if a_mask["K"] != data.mask["K"] or a_mask["source_train"] != data.mask["source_train"]:
        raise ValueError("B must retain protocol A's same fake mask and training split")
    descriptor = validate_descriptor({"dataset": dataset, "seed": seed, "line": "B", "source_stage": STAGE,
        "mask_sha256": data.mask["mask_sha256"], "shared_initialization_sha256": shared_initialization_sha256,
        "source_A_evidence_seal_sha256": source_A_evidence_seal_sha256})
    _write_once(job / "job_descriptor.json", canonical_bytes(descriptor) + b"\n")
    provenance = {**data.provenance, **descriptor, "stage": STAGE,
        "same_A_fake_mask_sha256": sha256(canonical_bytes(a_mask["K"])),
        "common_config": registry["common_config"], "evaluation": registry["evaluation"],
        "hidden_truth_runtime_access": False}
    inputs = job / "inputs"
    valid_entry = _write_once(inputs / "validation.jsonl", _view_payload(data.valid, range(len(data.valid))))
    valid_entry["path"] = "validation.jsonl"
    known = [i for i, label in enumerate(data.train.observed_labels) if label >= 0]
    known_entry = _write_once(inputs / "b1/known_train.jsonl", _view_payload(data.train, known))
    known_entry["path"] = "b1/known_train.jsonl"
    minimal_mask = {key: descriptor[key] for key in ("dataset", "seed", "line", "mask_sha256")}
    b1 = {"method": METHODS[0], "train": known_entry, "valid": valid_entry, "mask": minimal_mask,
        "provenance": {**provenance, "training_input": "frozen_R_union_K_only", "runtime_reads_U": False,
        "known_original_indices_sha256": sha256(canonical_bytes(known)),
        "known_sample_ids_sha256": sha256(canonical_bytes([data.train.sample_ids[i] for i in known])),
        "R_rows": len(data.mask["R"]["indices"]), "K_rows": len(data.mask["K"]["indices"])}}
    _write_once(inputs / "b1/manifest.json", canonical_bytes(b1) + b"\n")
    observed_entry = _write_once(inputs / "b2/observed_train.jsonl", _pdpl_view_payload(data.train))
    observed_entry["path"] = "b2/observed_train.jsonl"
    public_mask = {**minimal_mask, "protocol": data.mask["protocol"], "observed_labels": list(data.train.observed_labels),
                   **{name: {"indices": data.mask[name]["indices"]} for name in ("R", "K", "U")}}
    _validate_public_mask(data.train, public_mask, descriptor)
    b2 = {"method": METHODS[1], "train": observed_entry, "valid": valid_entry, "mask": public_mask,
          "provenance": {**provenance, "training_input": "full_observed_view_U_targets_minus_one", "runtime_reads_hidden_truth": False}}
    _write_once(inputs / "b2/manifest.json", canonical_bytes(b2) + b"\n")
    # Separate local vault, not among either worker's input files or manifests.
    frame, source_train = _read_frozen_split(root / "data/revision_clean", dataset, "train", _json(frozen / "data_manifest.json"))
    unlabeled = data.mask["U"]["indices"]
    vault_payload = b"".join(canonical_bytes({"original_row_index": i, "sample_id": data.train.sample_ids[i],
                        "hidden_label": int(frame.iloc[i]["label"])}) + b"\n" for i in unlabeled)
    vault = _write_once(job / "offline_only/hidden_truth.jsonl", vault_payload)
    vault_manifest = {"stage": STAGE, "dataset": dataset, "seed": seed, "line": "B", "mask_sha256": data.mask["mask_sha256"],
        "source_train": source_train, "hidden_truth": {"path": "hidden_truth.jsonl", **vault},
        "U_indices_sha256": sha256(canonical_bytes(unlabeled)),
        "U_sample_ids_sha256": sha256(canonical_bytes(data.mask["U"]["sample_ids"])),
        "U_rows": len(unlabeled), "read_policy": "after_all_24_training_runs_and_12_pair_gates_sealed_only",
        "training_package_include": False}
    vault_manifest_entry = _write_once(job / "offline_only/manifest.json", canonical_bytes(vault_manifest) + b"\n")
    report = {"stage": STAGE, "dataset": dataset, "seed": seed, "line": "B", "mask_sha256": data.mask["mask_sha256"],
        "R": len(data.mask["R"]["indices"]), "K": len(data.mask["K"]["indices"]), "U": len(unlabeled),
        "known_train_rows": len(known), "observed_train_rows": len(data.train), "valid_rows": len(data.valid),
        "same_A_fake_mask": True, "test_files_read": 0, "hidden_truth_in_training_views": False,
        "offline_manifest_relative_path": "offline_only/manifest.json", "offline_manifest_sha256": vault_manifest_entry["sha256"]}
    _write_once(job / "preparation_report.json", canonical_bytes(report) + b"\n")
    return report


def load_inputs(job_dir, method, replicate, descriptor):
    validate_descriptor(descriptor)
    paths = input_relative_paths(method, replicate)
    job = Path(job_dir)
    manifest = _json(job / paths[0])
    provenance = manifest["provenance"]
    if manifest["method"] != method:
        raise ValueError("Wrong B method input manifest")
    for key in ("dataset", "seed", "line", "source_stage", "mask_sha256", "shared_initialization_sha256", "source_A_evidence_seal_sha256"):
        if provenance[key] != descriptor[key]:
            raise ValueError("B input provenance differs from external descriptor: " + key)
    if manifest["train"]["path"] != paths[1].removeprefix("inputs/") or manifest["valid"]["path"] != "validation.jsonl":
        raise ValueError("B worker input access boundary violation")
    train_payload = _read(job / paths[1], manifest["train"]["sha256"])
    if method == METHODS[0]:
        train, indices = _load_view(train_payload, True)
        minimal = {key: descriptor[key] for key in ("dataset", "seed", "line", "mask_sha256")}
        if (manifest["mask"] != minimal or sha256(canonical_bytes(indices)) != provenance["known_original_indices_sha256"]
                or sha256(canonical_bytes(train.sample_ids)) != provenance["known_sample_ids_sha256"]):
            raise ValueError("B1 known-only view membership/identity changed")
    else:
        train, indices = _load_pdpl_view(train_payload)
        _validate_public_mask(train, manifest["mask"], descriptor)
    valid, _ = _load_view(_read(job / paths[2], manifest["valid"]["sha256"]), True)
    provenance = {**provenance, "runtime_train_sha256": manifest["train"]["sha256"], "runtime_valid_sha256": manifest["valid"]["sha256"],
        "actual_input_files": [{"path": relative, "sha256": sha256(_read(_safe(job, relative)))} for relative in paths]}
    return BInputs(train, valid, manifest["mask"], provenance, indices)


def load_b_pdpl_data(job_dir, replicate, descriptor):
    return load_inputs(job_dir, METHODS[1], replicate, descriptor)
