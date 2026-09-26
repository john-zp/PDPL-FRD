"""Validate two already completed runs; no training or performance selection."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pdpl_frd.controls.reproducibility import compare_pair
if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("pair_dir",type=Path)
    args=parser.parse_args()
    report=compare_pair(args.pair_dir)
    print(report["status"])
    raise SystemExit(0 if report["status"]=="PASS" else 1)
