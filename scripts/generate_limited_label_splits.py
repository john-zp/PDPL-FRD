import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdpl_frd.data import normalize_labels, save_known_fake_split, select_known_fake_indices


DEFAULT_DATASETS = [
    "amazon_cg_or",
    "bfrd_bengali",
    "vispamreviews",
    "ott_op_spam_corpus",
    "difraud_product_reviews",
]


def existing_split_matches(path: Path, num_train_samples: int, ratio: float, seed: int) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        int(payload.get("num_train_samples", -1)) == int(num_train_samples)
        and abs(float(payload.get("known_fake_ratio", -1.0)) - float(ratio)) < 1e-12
        and int(payload.get("seed", -1)) == int(seed)
    )


def main():
    parser = argparse.ArgumentParser(description="Generate reproducible known-fake split JSON files.")
    parser.add_argument("--processed_root", default="data/processed")
    parser.add_argument("--split_dir", default="experiments/splits")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20, 0.40, 1.00])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 2024, 2025])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    processed_root = Path(args.processed_root)
    split_root = Path(args.split_dir)
    created, skipped, missing, refreshed = [], [], [], []
    for dataset in args.datasets:
        train_path = processed_root / dataset / "train.csv"
        if not train_path.exists():
            missing.append(dataset)
            continue
        df = pd.read_csv(train_path)
        if "label" not in df.columns:
            missing.append(f"{dataset}: missing label column")
            continue
        labels = normalize_labels(df["label"])
        for ratio in args.ratios:
            ratio_tag = f"{ratio:.2f}"
            for seed in args.seeds:
                out_path = split_root / dataset / f"known_fake_ratio_{ratio_tag}_seed_{seed}.json"
                if existing_split_matches(out_path, len(labels), ratio, seed) and not args.overwrite:
                    skipped.append(str(out_path))
                    continue
                stale = out_path.exists()
                known_fake = select_known_fake_indices(labels, ratio, seed)
                save_known_fake_split(str(out_path), labels, known_fake, ratio, seed)
                (refreshed if stale else created).append(str(out_path))

    print(f"created={len(created)} refreshed={len(refreshed)} skipped={len(skipped)} missing={len(missing)}")
    if missing:
        print("missing:")
        for item in missing:
            print(f"- {item}")


if __name__ == "__main__":
    main()
