"""Reconstruct the exact study BFRD splits from locally acquired source CSVs.

No download, training, prediction, or new random split is performed. Obtain
fake.csv and non-fake.csv from the author-linked source in ../README.md.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "bfrd_bengali"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read_source(raw_files):
    records = {}
    for name in ("fake.csv", "non-fake.csv"):
        reader = csv.DictReader(io.StringIO(raw_files[name].decode("utf-8-sig")))
        if not {"Review", "Label"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected Review and Label columns in {name}")
        for row in reader:
            text = row["Review"].strip()
            source_label = int(row["Label"])
            expected = 0 if name == "fake.csv" else 1
            if source_label != expected:
                raise ValueError("Source label convention differs from the pinned BFRD version")
            # The author CSVs encode fake=0/non-fake=1; PDPL uses fake=1/genuine=0.
            label = str(1 - source_label)
            record = {"review_text": text, "label": label, "source_file": name,
                      "source_dataset": "bengali_fake_review_dataset"}
            key = digest(text.encode("utf-8"))
            if key in records and records[key] != record:
                raise ValueError("Conflicting source records share a text hash")
            records[key] = record
    return records


def reconstruct(raw_files):
    records = read_source(raw_files)
    manifest = json.loads((ROOT / "metadata/data_manifest.json").read_text(encoding="utf-8"))
    payloads = {}
    for entry in manifest["split_entries"]:
        if not entry["file"].startswith(DATASET + "/"):
            continue
        ids_path = ROOT / entry["split_ids_file"]
        if digest(ids_path.read_bytes()) != entry["split_ids_sha256"]:
            raise ValueError("Split-ID manifest checksum mismatch")
        with ids_path.open(encoding="utf-8", newline="") as stream:
            identities = list(csv.DictReader(stream))
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=entry["columns"], lineterminator="\r\n")
        writer.writeheader()
        for identity in identities:
            key = identity["text_sha256"]
            if key not in records:
                raise ValueError("A required text is absent; use the documented source version")
            expected_id = (f"{DATASET}:{identity['source_split']}:"
                           f"{identity['source_row_1based']}:{key[:20]}")
            if identity["sample_id"] != expected_id:
                raise ValueError("Split sample identity mismatch")
            writer.writerow({**records[key], "sample_id": expected_id,
                             "source_split": identity["source_split"],
                             "source_row_1based": identity["source_row_1based"],
                             "dataset_protocol": "mixed_dedup_v1"})
        raw = buffer.getvalue().encode("utf-8")
        if len(identities) != entry["rows"] or digest(raw) != entry["sha256"]:
            raise ValueError(f"Reconstructed bytes do not match the executed split: {entry['file']}")
        payloads[entry["file"]] = raw
    return payloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Local directory containing author-provided fake.csv and non-fake.csv")
    parser.add_argument("--output", type=Path, help="Separate local data root; contains bfrd_bengali/")
    parser.add_argument("--check-only", action="store_true", help="Verify in memory without writing data")
    args = parser.parse_args()
    if not args.check_only and args.output is None:
        parser.error("Use --output or --check-only")
    payloads = reconstruct({name: (args.source / name).read_bytes()
                            for name in ("fake.csv", "non-fake.csv")})
    if not args.check_only:
        targets = [args.output / name for name in payloads]
        if any(path.exists() for path in targets):
            raise FileExistsError("Refusing to overwrite an existing BFRD split")
        for name, raw in payloads.items():
            path = args.output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
    print(json.dumps({"verified_splits": len(payloads), "written": not args.check_only,
                      "checksums": {name: digest(raw) for name, raw in payloads.items()}}, indent=2))


if __name__ == "__main__":
    main()
