"""Executed data functions extracted unchanged; see metadata/preprocessing.json."""
import csv
import hashlib
import json
import unicodedata
from pathlib import Path
from collections import Counter, defaultdict
DATASETS=("amazon_cg_or", "bfrd_bengali", "ott_op_spam_corpus", "difraud_product_reviews")
PROTOCOL="mixed_dedup_v1"

def stable_sample_id(namespace, split, row_1based, text):
    digest = hashlib.sha256(str(text).encode("utf-8")).hexdigest()
    return f"{namespace}:{split}:{int(row_1based)}:{digest[:20]}"



def normalized_review_text(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())



def binary_label(value):
    names = {"real": 0, "genuine": 0, "truthful": 0, "human": 0, "fake": 1, "deceptive": 1, "spam": 1, "generated": 1}
    key = str(value).strip().casefold()
    if key in names:
        return names[key]
    number = float(key)
    if number not in (0.0, 1.0):
        raise ValueError(f"Nonbinary label: {value!r}")
    return int(number)



def prepare(data_root, output_root, datasets=DATASETS):
    data_root, output_root = Path(data_root).resolve(), Path(output_root).resolve()
    if data_root == output_root or data_root in output_root.parents and output_root.name in datasets:
        raise ValueError("Clean data needs a separate root directory.")
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError("Refusing to overwrite revision-clean data: " + str(output_root))
    # Plan every removal before writing any derived CSV.
    outputs, removals, sources, counts = [], [], [], []
    for dataset in datasets:
        groups, splits = defaultdict(list), {}
        for split in ("train", "valid", "test"):
            path = data_root / dataset / (split + ".csv")
            with path.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames
                rows = list(reader)
            if "review_text" not in columns or "label" not in columns:
                raise ValueError("Expected processed review_text,label columns: " + str(path))
            if set(columns) & {"sample_id", "source_split", "source_row_1based", "dataset_protocol"}:
                raise ValueError("Input must be the original processed data, not an already-clean copy.")
            sources.append({"file": f"{dataset}/{split}.csv", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "rows": len(rows)})
            splits[split] = (columns, rows)
            for i, row in enumerate(rows, 1):
                row.update(sample_id=stable_sample_id(dataset, split, i, row["review_text"]),
                           source_split=split, source_row_1based=i, dataset_protocol=PROTOCOL)
                groups[normalized_review_text(row["review_text"])].append(row)
        removed = set()
        priority = {"test": 0, "valid": 1, "train": 2}
        for norm, rows in groups.items():
            conflict = len({binary_label(r["label"]) for r in rows}) > 1
            keeper = None if conflict or not norm else min(rows, key=lambda r: (priority[r["source_split"]], r["source_row_1based"]))
            for row in rows:
                if row is keeper:
                    continue
                reason = "empty_normalized_text" if not norm else "conflicting_normalized_labels" if conflict else "normalized_duplicate"
                removed.add(row["sample_id"])
                removals.append({"dataset": dataset, "sample_id": row["sample_id"], "source_split": row["source_split"],
                                 "source_row_1based": row["source_row_1based"], "label": binary_label(row["label"]),
                                 "reason": reason, "retained_sample_id": keeper["sample_id"] if keeper else None,
                                 "normalized_sha256": hashlib.sha256(norm.encode("utf-8")).hexdigest()})
        for split, (columns, rows) in splits.items():
            retained = [r for r in rows if r["sample_id"] not in removed]
            labels = Counter(binary_label(r["label"]) for r in retained)
            if not labels[0] or not labels[1]:
                raise ValueError(f"Cleaning would empty a class: {dataset}/{split}")
            counts.append({"dataset": dataset, "split": split, "original": len(rows), "retained": len(retained),
                           "removed": len(rows)-len(retained), "genuine": labels[0], "fake": labels[1]})
            outputs.append((f"{dataset}/{split}.csv", columns + ["sample_id", "source_split", "source_row_1based", "dataset_protocol"], retained))
    output_root.mkdir(parents=True, exist_ok=True)
    output_files = []
    for relative, columns, rows in outputs:
        target = output_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        output_files.append({"file": relative, "sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "rows": len(rows)})
    with (output_root / "removals.jsonl").open("x", encoding="utf-8") as stream:
        for row in removals:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "protocol": PROTOCOL,
        "rules": ["Within each dataset: normalize Unicode NFKC, casefold and collapse whitespace; retain punctuation.",
                  "Remove every member of a normalized-text group with conflicting binary labels; remove empty normalized text.",
                  "For remaining duplicate groups retain test first, then valid, then train; lowest original source row breaks ties.",
                  "Keep original split membership and row order of retained samples. Do not use model predictions or performance.",
                  "Do not pool old and cleaned-protocol metrics. Validation/test size and train prevalence may change."],
        "source_root": str(data_root), "source_files": sources, "output_files": output_files,
        "split_counts": counts, "removed_rows": len(removals),
        "removals_sha256": hashlib.sha256((output_root / "removals.jsonl").read_bytes()).hexdigest(),
        "scope_limit": "Exact/normalized matching only. Semantic/paraphrase near-duplicates and author-disjointness are not established.",
        "entity_note": "Amazon product_id contains category names such as Books_5; category overlap is not verified product-entity leakage."
    }
    with (output_root / "preparation_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    return manifest


