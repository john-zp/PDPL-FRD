import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdpl_frd.data import LABEL_COL_CANDIDATES, TEXT_COL_CANDIDATES, normalize_labels


EXPECTED_DATASETS = [
    "amazon_cg_or",
    "bfrd_bengali",
    "vispamreviews",
    "ott_op_spam_corpus",
    "difraud_product_reviews",
]

DATASET_METADATA = {
    "amazon_cg_or": {"language": "English", "domain": "Amazon product reviews"},
    "bfrd_bengali": {"language": "Bengali", "domain": "Product reviews"},
    "vispamreviews": {"language": "Vietnamese", "domain": "Product/service reviews"},
    "ott_op_spam_corpus": {"language": "English", "domain": "Hotel reviews"},
    "difraud_product_reviews": {"language": "English", "domain": "Product reviews"},
}


def find_source_root(base: Path) -> Path:
    nested = base / "LLM_PDPL_experiment_datasets"
    return nested if nested.exists() else base


def find_column(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def clean_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    text_col = find_column(df.columns, TEXT_COL_CANDIDATES)
    label_col = find_column(df.columns, LABEL_COL_CANDIDATES)
    if text_col is None or label_col is None:
        raise ValueError(f"{path} lacks required text/label columns; columns={list(df.columns)}")
    df = df.rename(columns={text_col: "review_text", label_col: "label"}).copy()
    df = df.dropna(subset=["review_text", "label"])
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"] != ""].copy()
    df["label"] = normalize_labels(df["label"])
    df = df[df["label"].isin([0, 1])].copy()
    leading = ["review_text", "label"]
    trailing = [c for c in df.columns if c not in leading]
    return df[leading + trailing].reset_index(drop=True)


def write_markdown_table(stats: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        f.write("# Dataset Statistics\n\n")
        if stats.empty:
            f.write("No processed datasets were found.\n")
            return
        cols = list(stats.columns)
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("| " + " | ".join(["---"] * len(cols)) + " |\n")
        for _, row in stats.iterrows():
            f.write("| " + " | ".join(str(row[c]) for c in cols) + " |\n")
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description="Prepare LLM-PDPL experiment datasets.")
    parser.add_argument("--raw_root", default="data/experiment_datasets", help="Unzipped dataset package root.")
    parser.add_argument("--processed_root", default="data/processed")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()

    raw_root = find_source_root(Path(args.raw_root))
    processed_root = Path(args.processed_root)
    results_dir = Path(args.results_dir)
    processed_root.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    stats_rows = []
    missing = []
    for dataset in EXPECTED_DATASETS:
        src_dir = raw_root / dataset
        out_dir = processed_root / dataset
        split_paths = {split: src_dir / f"{split}.csv" for split in ["train", "valid", "test"]}
        if not src_dir.exists() or not all(path.exists() for path in split_paths.values()):
            missing_splits = [split for split, path in split_paths.items() if not path.exists()]
            missing.append({"dataset": dataset, "missing_splits": ",".join(missing_splits)})
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        meta = DATASET_METADATA.get(dataset, {"language": "unknown", "domain": "unknown"})
        for split, path in split_paths.items():
            df = clean_split(path)
            df.to_csv(out_dir / f"{split}.csv", index=False)
            num_fake = int((df["label"] == 1).sum())
            num_real = int((df["label"] == 0).sum())
            stats_rows.append(
                {
                    "dataset": dataset,
                    "language": meta["language"],
                    "domain": meta["domain"],
                    "split": split,
                    "num_samples": int(len(df)),
                    "num_real": num_real,
                    "num_fake": num_fake,
                    "fake_ratio": round(num_fake / len(df), 6) if len(df) else 0.0,
                }
            )

    stats = pd.DataFrame(
        stats_rows,
        columns=["dataset", "language", "domain", "split", "num_samples", "num_real", "num_fake", "fake_ratio"],
    )
    stats.to_csv(results_dir / "dataset_statistics.csv", index=False)
    write_markdown_table(stats, results_dir / "dataset_statistics.md")
    pd.DataFrame(missing, columns=["dataset", "missing_splits"]).to_csv(results_dir / "missing_datasets.csv", index=False)
    print(f"Processed {stats['dataset'].nunique() if not stats.empty else 0} datasets into {processed_root}")
    if missing:
        print("Datasets missing complete train/valid/test splits:")
        for row in missing:
            print(f"- {row['dataset']}: {row['missing_splits']}")


if __name__ == "__main__":
    main()
