"""Check study data bytes against the frozen input identities; no ML imports."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "revision_clean")
    parser.add_argument("--require-bfrd", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "metadata/data_manifest.json").read_text(encoding="utf-8"))
    checked, missing = [], []
    for entry in manifest["split_entries"]:
        path = args.data / entry["file"]
        if not path.exists() and not entry["redistributed"] and not args.require_bfrd:
            missing.append(entry["file"])
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Executed-data checksum mismatch: {entry['file']}")
        checked.append(entry["file"])
    print(json.dumps({"verified": checked, "locally_reconstruct_bfrd": missing}, indent=2))


if __name__ == "__main__":
    main()
