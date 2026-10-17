"""Deterministic shared/private initialization and frozen local model inputs."""
import hashlib
import json
import os
from pathlib import Path
import platform
import random

import numpy as np
import torch
from torch import nn

from .model import MLP, PDPLFakeReviewModel, TransformerTextEncoder
from .reproducibility import configure_strict_execution, execution_settings, state_sha256


SHARED_PREFIXES = ("encoder.", "semantic_learner.", "classifier.")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")


def write_json(path, value):
    # Exclusive artifacts: a failed/complete run cannot be silently reused.
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(json_bytes(value))


def configure(seed):
    configure_strict_execution()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(4)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CanonicalModel(PDPLFakeReviewModel):
    """Original text-only paths, initialized without private-module RNG coupling.

    Shared construction is encoder -> semantic MLP -> classifier under seed.
    The private fake MLP has its own forked CPU RNG, also seeded with that seed.
    Both forks restore the caller's training RNG. Future CE constructs/copies
    only the shared subtrees under this same protocol.
    """
    def __init__(self, encoder_factory, hidden_dim, dropout, seed):
        nn.Module.__init__(self)
        self.encoder_type = "canonical"
        self.use_llm_features = False
        self.use_disentanglement = True
        self.signal_projection = None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.encoder = encoder_factory()
            self.semantic_learner = MLP(self.encoder.output_dim, hidden_dim, hidden_dim, dropout)
            self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, hidden_dim),
                                            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.fake_learner = MLP(self.encoder.output_dim, hidden_dim, hidden_dim, dropout)
        self.initialization_protocol = {"id": "canonical_shared_private_forked_cpu_rng_v1",
                                        "shared_seed": seed, "private_fake_seed": seed,
                                        "shared_prefixes": list(SHARED_PREFIXES),
                                        "shared_construction_order": ["encoder", "semantic_learner", "classifier"],
                                        "private_rng_isolated": True, "training_rng_restored_after_construction": True}

    def initialization_hashes(self):
        state = self.state_dict()
        shared = {k: v for k, v in state.items() if k.startswith(SHARED_PREFIXES)}
        private = {k: v for k, v in state.items() if not k.startswith(SHARED_PREFIXES)}
        return {"shared_path_sha256": state_sha256(shared), "private_pdpl_sha256": state_sha256(private),
                "full_A3_model_sha256": state_sha256(state), "protocol": self.initialization_protocol}


def verify_model_cache(snapshot, official, common):
    snapshot = Path(snapshot)
    if official["id"] != common["backbone"] or official["sha"] != common["backbone_revision"] or snapshot.name != official["sha"]:
        raise ValueError("Frozen model revision mismatch")
    files = []
    for entry in official["files"]:
        path = snapshot / entry["rfilename"]
        if path.stat().st_size != entry["size"]:
            raise ValueError("Model file size mismatch: " + path.name)
        digest = file_sha256(path)
        if "lfs" in entry:
            valid = digest == entry["lfs"]["sha256"]
        else:
            data = path.read_bytes()
            valid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() == entry["blobId"]
        if not valid:
            raise ValueError("Model cache hash mismatch: " + path.name)
        files.append({"name": path.name, "sha256": digest, "bytes": entry["size"]})
    return {"model": common["backbone"], "revision": common["backbone_revision"], "files": files}


class TokenizedView:
    def __init__(self, observed, tokenizer, max_length):
        self.observed = observed
        self.encodings = tokenizer(list(observed.texts), max_length=max_length, truncation=True,
                                   padding="max_length", return_tensors="pt")
        self.labels = torch.tensor(observed.observed_labels, dtype=torch.long)

    def batch(self, indices, device):
        index = torch.as_tensor(np.asarray(indices), dtype=torch.long)
        return {k: v[index].to(device) for k, v in self.encodings.items()}

    def fingerprint(self):
        return state_sha256({"encodings": dict(self.encodings), "observed_labels": self.labels,
                             "sample_ids": self.observed.sample_ids})


def environment_record():
    import transformers
    import sklearn
    return {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
            "transformers": transformers.__version__, "sklearn": sklearn.__version__, "platform": platform.platform(),
            "torch_num_threads": torch.get_num_threads(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"), "backend": execution_settings(),
            "GPU": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "GPU_total_memory": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None}


def make_transformer_model(snapshot, common, seed):
    return CanonicalModel(lambda: TransformerTextEncoder(str(snapshot), local_files_only=True),
                          common["hidden_dim"], common["dropout"], seed)
