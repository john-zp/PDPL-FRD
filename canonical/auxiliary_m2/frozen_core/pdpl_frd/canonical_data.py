"""Frozen canonical label views and the published group-aware pair sampler.

True training labels are used only inside preparation. Returned training views
contain observed labels (0/1/-1), text, stable sample IDs and grouping keys.
This module does not tokenize, train, inspect test data or construct an A1 sampler.
"""
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class ObservedDataset:
    sample_ids: tuple
    texts: tuple
    group_keys: tuple
    observed_labels: tuple

    def __post_init__(self):
        for name in ("sample_ids", "texts", "group_keys", "observed_labels"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        n = len(self.sample_ids)
        if not n or any(len(getattr(self, key)) != n for key in ("texts", "group_keys", "observed_labels")):
            raise ValueError("Observed view columns must be aligned and nonempty")
        if len(set(self.sample_ids)) != n or any(not isinstance(s, str) or not s for s in self.sample_ids):
            raise ValueError("Observed view needs unique nonempty stable IDs")
        if any(v not in (-1, 0, 1) for v in self.observed_labels):
            raise ValueError("Observed labels must be -1/0/1")

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        return {"sample_id": self.sample_ids[index], "text": self.texts[index],
                "group": self.group_keys[index], "observed_label": self.observed_labels[index]}

    def known_real_indices(self):
        return np.flatnonzero(np.asarray(self.observed_labels) == 0).astype(np.int64)

    def known_fake_indices(self):
        return np.flatnonzero(np.asarray(self.observed_labels) == 1).astype(np.int64)

    def unlabeled_indices(self):
        return np.flatnonzero(np.asarray(self.observed_labels) == -1).astype(np.int64)


@dataclass(frozen=True)
class CanonicalData:
    train: ObservedDataset
    valid: ObservedDataset
    mask: dict
    provenance: dict


def selected_class_indices(labels, label, fraction, seed):
    """Frozen row-order shuffle -> Python round -> sorted retained indices."""
    indices = np.flatnonzero(np.asarray(labels) == label).astype(np.int64)
    np.random.RandomState(seed).shuffle(indices)
    return np.sort(indices[:int(round(float(fraction) * len(indices)))])


def _group_keys(frame):
    # Keep the released data.py rule, including R's first-appearance group order.
    columns = ["product_id", "rating"] if "product_id" in frame and "rating" in frame else (["product_id"] if "product_id" in frame else [])
    if not columns:
        return tuple(("all",) for _ in range(len(frame)))
    if frame[columns].isna().any().any():
        raise ValueError("Missing grouping values require an explicit frozen convention")
    return tuple(tuple(value.item() if isinstance(value, np.generic) else value for value in row)
                 for row in frame[columns].itertuples(index=False, name=None))


def _read_frozen_split(data_root, dataset, split, manifest):
    if split not in ("train", "valid"):
        raise ValueError("Canonical preparation permits train/valid only")
    relative = f"{dataset}/{split}.csv"
    entries = [row for row in manifest["split_entries"] if row["file"] == relative]
    if len(entries) != 1:
        raise ValueError("Missing or ambiguous split in data_manifest: " + relative)
    payload = (Path(data_root) / relative).read_bytes()
    entry = entries[0]
    if sha256(payload) != entry["sha256"]:
        raise ValueError("Frozen CSV hash mismatch: " + relative)
    frame = pd.read_csv(io.BytesIO(payload))
    required = {"review_text", "label", "sample_id", "dataset_protocol", "source_split"}
    if not required.issubset(frame.columns) or len(frame) != entry["rows"]:
        raise ValueError("Frozen CSV schema/count mismatch: " + relative)
    if frame["sample_id"].isna().any() or frame["sample_id"].duplicated().any():
        raise ValueError("Missing or duplicated frozen sample IDs")
    if not frame["dataset_protocol"].eq(manifest["inherited_preprocessing_protocol"]).all() or not frame["source_split"].eq(split).all():
        raise ValueError("Frozen split provenance mismatch")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Frozen CSV must already use binary 0/1 labels")
    return frame, {"file": relative, "sha256": entry["sha256"], "rows": len(frame)}


def seal_mask(mask_path, expected):
    """Create once; existing masks must have identical content and self-hash."""
    path = Path(mask_path)
    content = {key: value for key, value in expected.items() if key != "mask_sha256"}
    if expected.get("mask_sha256") != sha256(canonical_bytes(content)):
        raise ValueError("Invalid expected mask content hash")
    encoded = canonical_bytes(expected) + b"\n"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != expected:
            raise ValueError("Existing mask differs; refusing overwrite/reselection: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(encoded)
    except FileExistsError:
        # A concurrent creator can only supply exactly the same frozen mask.
        if json.loads(path.read_text(encoding="utf-8")) != expected:
            raise ValueError("Concurrent mask differs; refusing overwrite")


def prepare_canonical_data(data_root, dataset, seed, line, mask_path, data_manifest_path, protocol_registry_path):
    """Verify and mask train/valid; discard true train labels before returning."""
    manifest_payload = Path(data_manifest_path).read_bytes()
    registry_payload = Path(protocol_registry_path).read_bytes()
    manifest, registry = json.loads(manifest_payload), json.loads(registry_payload)
    if line not in ("A", "B") or dataset not in registry["data"]["datasets"] or seed not in registry["data"]["seeds"]:
        raise ValueError("Line/dataset/seed is outside the frozen canonical grid")
    line_config = registry["lines"][line]
    fake_fraction, real_fraction = line_config["fake_observed_fraction"], line_config["genuine_observed_fraction"]
    if fake_fraction != .2 or real_fraction != (1 if line == "A" else .2):
        raise ValueError("Known-label fractions differ from the approved A/B rules")
    if manifest["inherited_preprocessing_protocol"] != "mixed_dedup_v1":
        raise ValueError("Unexpected frozen preprocessing protocol")
    train_frame, train_fingerprint = _read_frozen_split(data_root, dataset, "train", manifest)
    valid_frame, valid_fingerprint = _read_frozen_split(data_root, dataset, "valid", manifest)
    labels = train_frame["label"].to_numpy(dtype=np.int64)
    known_fake = selected_class_indices(labels, 1, fake_fraction, seed)
    known_real = np.flatnonzero(labels == 0).astype(np.int64) if line == "A" else selected_class_indices(labels, 0, real_fraction, seed)
    observed = np.full(len(labels), -1, dtype=np.int64)
    observed[known_real], observed[known_fake] = 0, 1
    unlabeled = np.flatnonzero(observed == -1).astype(np.int64)
    sample_ids = tuple(train_frame["sample_id"].astype(str))
    mask = {"schema_version": 1, "line": line, "protocol": line_config["protocol"],
            "dataset": dataset, "seed": int(seed), "source_train": train_fingerprint,
            "fake_observed_fraction": float(fake_fraction), "genuine_observed_fraction": float(real_fraction),
            "mask_rule": "dedicated_RandomState_seed_shuffle_original_class_indices_then_round_fraction_then_sort",
            "sample_id_order_sha256": sha256(canonical_bytes(sample_ids)),
            "observed_labels_sha256": sha256(canonical_bytes(observed.tolist()))}
    for name, indices in (("R", known_real), ("K", known_fake), ("U", unlabeled)):
        mask[name] = {"indices": indices.tolist(), "sample_ids": [sample_ids[int(i)] for i in indices]}
    mask["mask_sha256"] = sha256(canonical_bytes(mask))
    train = ObservedDataset(sample_ids, tuple(train_frame["review_text"].fillna("").astype(str)),
                            _group_keys(train_frame), tuple(int(v) for v in observed))
    valid = ObservedDataset(tuple(valid_frame["sample_id"].astype(str)), tuple(valid_frame["review_text"].fillna("").astype(str)),
                            _group_keys(valid_frame), tuple(int(v) for v in valid_frame["label"]))
    # The source DataFrames and unmasked labels never become attributes of either view.
    seal_mask(mask_path, mask)
    return CanonicalData(train, valid, mask, {"data_manifest_sha256": sha256(manifest_payload),
                          "protocol_registry_sha256": sha256(registry_payload),
                          "input_files": [train_fingerprint, valid_fingerprint],
                          "mask_sha256": mask["mask_sha256"], "mask_file_sha256": sha256(Path(mask_path).read_bytes()),
                          "training_labels_exposed": "observed_label_only", "test_files_read": 0})


class GroupAwarePairSampler:
    """Published pair sampling, with its own continuous NumPy RandomState."""
    def __init__(self, train, seed):
        self.train = train
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)
        self.steps = 0

    def sample(self, current_q_indices, n_pairs=16):
        if n_pairs != 16:
            raise ValueError("Canonical pair budget is frozen at 16 pairs per step")
        real_idx = self.train.known_real_indices()
        q = list(current_q_indices)
        if any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in q):
            raise ValueError("Q must contain integer row indices")
        if len(q) != len(set(q)) or not set(q).issubset(set(self.train.unlabeled_indices().tolist())):
            raise ValueError("Q must be a unique subset of the fixed unlabeled pool")
        fake_idx = np.asarray(sorted(set(self.train.known_fake_indices().tolist()) | set(q)), dtype=np.int64)
        if not len(real_idx) or not len(fake_idx):
            raise RuntimeError("Need known genuine and known/pseudo fake for preference pairs")
        group_to_real, group_to_fake = {}, {}
        for idx in real_idx:
            group_to_real.setdefault(self.train.group_keys[int(idx)], []).append(int(idx))
        for idx in fake_idx:
            group_to_fake.setdefault(self.train.group_keys[int(idx)], []).append(int(idx))
        shared_groups = [group for group in group_to_real if group in group_to_fake]
        winners, losers = [], []
        if shared_groups:
            for _ in range(n_pairs):
                group = shared_groups[self.rng.randint(len(shared_groups))]
                winners.append(self.rng.choice(group_to_real[group]))
                losers.append(self.rng.choice(group_to_fake[group]))
        else:
            winners = self.rng.choice(real_idx, size=n_pairs, replace=True).tolist()
            losers = self.rng.choice(fake_idx, size=n_pairs, replace=True).tolist()
        self.steps += 1
        return np.asarray(winners, dtype=np.int64), np.asarray(losers, dtype=np.int64)

    def state_dict(self):
        name, values, position, has_gauss, cached_gaussian = self.rng.get_state()
        return {"sampler": "legacy_group_aware_dedicated_RandomState_v1", "seed": self.seed, "steps": self.steps,
                "rng_state": [name, values.tolist(), position, has_gauss, cached_gaussian]}

    def load_state_dict(self, state):
        if state["sampler"] != "legacy_group_aware_dedicated_RandomState_v1" or state["seed"] != self.seed:
            raise ValueError("Sampler state identity mismatch")
        name, values, position, has_gauss, cached_gaussian = state["rng_state"]
        self.rng.set_state((name, np.asarray(values, dtype=np.uint32), position, has_gauss, cached_gaussian))
        self.steps = int(state["steps"])
