"""Synthetic provenance checks; no research text or research evaluation is loaded."""
import csv
import json
import pytest

from pdpl_frd.data_preparation import prepare, stable_sample_id


def test_split_priority_conflicts_and_original_bytes(tmp_path):
    root = tmp_path / "input" / "synthetic"
    root.mkdir(parents=True)
    fixture = {
        "train": [("train genuine", 0), ("train fake", 1), ("ＡＢＣ  word", 0), ("Conflict", 0)],
        "valid": [("valid genuine", 0), ("valid fake", 1), ("abc word", 0), ("conflict", 1)],
        "test": [("test genuine", 0), ("test fake", 1), ("ABC word", 0)],
    }
    for split, rows in fixture.items():
        with (root / (split + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["review_text", "label"])
            writer.writerows(rows)
    out = tmp_path / "prepared"
    result = prepare(root.parent, out, datasets=("synthetic",))
    assert result["removed_rows"] == 4
    rows = {}
    for split in fixture:
        with (out / "synthetic" / (split + ".csv")).open(encoding="utf-8", newline="") as stream:
            rows[split] = list(csv.DictReader(stream))
    assert [r["review_text"] for r in rows["test"]] == ["test genuine", "test fake", "ABC word"]
    assert rows["test"][-1]["sample_id"] == stable_sample_id("synthetic", "test", 3, "ABC word")
    assert len(rows["train"]) == len(rows["valid"]) == 2
    removals = [json.loads(x) for x in (out / "removals.jsonl").read_text().splitlines()]
    assert sorted(r["reason"] for r in removals) == ["conflicting_normalized_labels"] * 2 + ["normalized_duplicate"] * 2
    with pytest.raises(FileExistsError):
        prepare(root.parent, out, datasets=("synthetic",))
