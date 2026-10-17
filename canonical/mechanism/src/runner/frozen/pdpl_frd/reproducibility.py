"""Strict execution for the versioned repair protocol; legacy runs are unchanged."""
import hashlib
import json
import os
import random

import numpy as np
import torch


STRICT_PROTOCOLS = {"repair_execution_v3", "smoke_repair_execution_v3"}
CUBLAS_CONFIGS = {":4096:8", ":16:8"}


def execution_settings():
    """Read actual backend settings, without initializing CUDA or consuming RNG."""
    return {
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def configure_strict_execution():
    # Importing torch / checking device availability does not create a cuBLAS
    # workspace. Refuse an already initialized CUDA context instead of assuming
    # that changing its environment now will affect existing handles.
    if torch.cuda.is_initialized():
        raise RuntimeError("Strict execution requires a fresh process before CUDA initialization.")
    configured = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if configured is not None and configured not in CUBLAS_CONFIGS:
        raise ValueError("Conflicting CUBLAS_WORKSPACE_CONFIG; use :4096:8 or :16:8 in a fresh process.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return execution_settings()


def rng_state_snapshot():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
    }


def state_sha256(value):
    """Hash nested training state by content, excluding serialization addresses.

    Copy one tensor at a time to CPU so optimizer auditing does not duplicate the
    full GPU optimizer in RAM. This is an audit digest, not a resume checkpoint.
    """
    digest = hashlib.sha256()

    def token(item):
        digest.update(json.dumps(item, sort_keys=True, allow_nan=False).encode("utf-8") + b"\0")

    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            token(["tensor", str(tensor.dtype), list(tensor.shape)])
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, np.ndarray):
            array = np.ascontiguousarray(item)
            if array.dtype.hasobject:
                raise TypeError("Object arrays cannot be content-hashed.")
            token(["ndarray", array.dtype.str, list(array.shape)])
            digest.update(array.tobytes())
        elif isinstance(item, dict):
            token(["dict", len(item)])
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            token([type(item).__name__, len(item)])
            for entry in item:
                visit(entry)
        elif isinstance(item, np.generic):
            visit(item.item())
        elif item is None or isinstance(item, (str, int, float, bool)):
            token([type(item).__name__, item])
        else:
            raise TypeError("Unsupported state component: " + type(item).__name__)

    visit(value)
    return digest.hexdigest()
