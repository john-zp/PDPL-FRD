"""Lossless repeat storage: link only independently generated identical bytes."""
import os
from pathlib import Path

from pdpl_frd.canonical_runtime import file_sha256

ROOT = Path(__file__).resolve().parents[2]


def commit(pending, destination, replicate):
    pending, destination = Path(pending).resolve(), Path(destination).resolve()
    if not pending.is_relative_to(ROOT) or not destination.is_relative_to(ROOT):
        raise ValueError("Checkpoint commit must stay in the independent mechanism scope")
    reference = destination.parent.parent / "replicate_1" / "best.pt"
    if reference.is_symlink():
        raise ValueError("Repeat checkpoint must be an ordinary file in this new scope")
    if replicate == "replicate_2" and reference.is_file():
        before = reference.stat()
        reference_sha, pending_sha = file_sha256(reference), file_sha256(pending)
        after = reference.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError("Replicate-1 checkpoint changed during identity comparison")
        if reference_sha == pending_sha and before.st_size == pending.stat().st_size:
            link = pending.with_name("best.identical_link.pending.pt")
            try:
                os.link(reference, link)
            except OSError:
                # Same selected bytes remain available in the independently
                # generated pending checkpoint; no semantic or budget fallback.
                os.replace(pending, destination)
                return
            os.replace(link, destination)
            pending.unlink()
            return
    os.replace(pending, destination)
