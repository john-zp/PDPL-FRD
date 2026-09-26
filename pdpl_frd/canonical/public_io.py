"""Portable read boundary for locally prepared, hash-bound observed-label views.

Preparation and training are separate commands. Known-only CE never opens the
progressive view. Revised v1 opens it only through the step-200 callback.
No test, hidden-truth or provider payload file is accepted by this loader.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from ..canonical_data import ObservedDataset, canonical_bytes


def _hash(payload):
    return hashlib.sha256(payload).hexdigest()


def read_prepared_manifest(path):
    path = Path(path).resolve()
    payload = path.read_bytes()
    manifest = json.loads(payload)
    identity = manifest["identity"]
    if (manifest.get("schema_version") != 1 or identity.get("dataset") not in
            ("amazon_cg_or", "bfrd_bengali") or identity.get("seed") not in
            (42, 2024, 2025) or identity.get("line") not in ("A", "B")):
        raise ValueError("Prepared identity is outside the published scope")
    if set(manifest["files"]) != {"known_train", "progressive_train", "validation"}:
        raise ValueError("Only observed train views and validation are permitted")
    mask = manifest["mask"]
    if any(mask[k] != identity[k] for k in ("dataset", "seed", "line")):
        raise ValueError("Prepared mask identity mismatch")
    content = {k: v for k, v in mask.items() if k != "mask_sha256"}
    if _hash(canonical_bytes(content)) != mask["mask_sha256"]:
        raise ValueError("Prepared mask content hash mismatch")
    pools = [set(mask[k]["indices"]) for k in ("R", "K", "U")]
    if not pools[0] or not pools[1] or any(pools[i] & pools[j] for i in range(3) for j in range(i)):
        raise ValueError("R/K/U mask must be disjoint with both known classes")
    return path, manifest, _hash(payload)


def _view(root, entry, role):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts or any("test" in part.lower() for part in relative.parts):
        raise ValueError("View paths must be local relative development-only paths")
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("View path escapes prepared input directory")
    payload = path.read_bytes()
    if _hash(payload) != entry["sha256"]:
        raise ValueError("Prepared view file hash mismatch: " + role)
    value = json.loads(payload)
    required = {"sample_ids", "texts", "group_keys", "observed_labels", "original_indices"}
    if set(value) != required:
        raise ValueError("Views must contain exactly the documented observed fields")
    view = ObservedDataset(value["sample_ids"], value["texts"],
                           [tuple(g) for g in value["group_keys"]], value["observed_labels"])
    original = tuple(value["original_indices"])
    if len(original) != len(view) or len(set(original)) != len(original) or any(type(i) is not int or i < 0 for i in original):
        raise ValueError("Original row indices must be aligned unique nonnegative integers")
    if role in ("known_train", "validation") and view.unlabeled_indices().size:
        raise ValueError("Known-only/validation input contains unlabeled records")
    return view, original


def load_prepared(path, view="progressive_train"):
    if view not in ("known_train", "progressive_train"):
        raise ValueError("Unknown training view")
    path, manifest, digest = read_prepared_manifest(path)
    train, original = _view(path.parent, manifest["files"][view], view)
    valid, _ = _view(path.parent, manifest["files"]["validation"], "validation")
    mask = manifest["mask"]
    observed = {int(i): label for label, name in ((0, "R"), (1, "K"), (-1, "U")) for i in mask[name]["indices"]}
    expected = sorted(i for i, label in observed.items() if view == "progressive_train" or label >= 0)
    if list(original) != expected or tuple(observed[i] for i in original) != train.observed_labels:
        raise ValueError("View order/observed labels differ from the frozen R/K/U mask")
    if view == "progressive_train" and list(original) != list(range(len(train))):
        raise ValueError("Progressive view must preserve full original row order")
    for name in ("R", "K", "U"):
        entry = mask[name]
        if "sample_ids" in entry:
            actual = {row: sid for row, sid in zip(original, train.sample_ids)}
            for row, sid in zip(entry["indices"], entry["sample_ids"]):
                if row in actual and actual[row] != sid:
                    raise ValueError("View sample identity differs from mask")
    provenance = {"prepared_manifest_sha256": digest, "mask_sha256": mask["mask_sha256"],
                  "training_view": view, "source_hashes": manifest.get("source", {}),
                  "test_files_read": 0, "training_labels_exposed": "observed_label_only",
                  "input_files": {k: manifest["files"][k]["sha256"] for k in (view, "validation")}}
    return SimpleNamespace(train=train, valid=valid, mask=mask, provenance=provenance,
                           original_indices=original, source_trace=None)
