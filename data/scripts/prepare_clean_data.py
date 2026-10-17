"""Run the unchanged executed mixed_dedup_v1 function on licensed processed splits."""
import argparse
import json
from pathlib import Path
from mixed_dedup_v1 import prepare

DATASETS = ("amazon_cg_or", "bfrd_bengali", "ott_op_spam_corpus", "difraud_product_reviews")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dataset", choices=DATASETS, action="append")
    args = parser.parse_args()
    result = prepare(args.source, args.output, tuple(args.dataset or DATASETS))
    print(json.dumps({"protocol": result["protocol"], "output_files": result["output_files"]}, indent=2))


if __name__ == "__main__":
    main()
