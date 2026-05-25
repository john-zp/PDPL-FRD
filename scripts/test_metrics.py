import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdpl_frd.metrics import RESULT_METRIC_COLUMNS, compute_metrics_from_scores


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def run_case(name, y_true, y_score):
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= 0.5).astype(int)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        metrics = compute_metrics_from_scores(y_true, y_score, y_pred)
    missing = [m for m in RESULT_METRIC_COLUMNS if m not in metrics]
    return {
        "case": name,
        "y_true": y_true.tolist(),
        "y_score": y_score.tolist(),
        "y_pred": y_pred.tolist(),
        "missing_required_metrics": missing,
        "warnings": [str(w.message) for w in caught],
        "metrics": clean(metrics),
    }


def main():
    cases = [
        ("fixed_example", [0, 0, 1, 1, 1], [0.1, 0.4, 0.8, 0.7, 0.2]),
        ("all_real", [0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4]),
        ("all_fake", [1, 1, 1, 1], [0.6, 0.7, 0.8, 0.9]),
        ("no_positive_predictions", [0, 1, 1, 0], [0.1, 0.2, 0.3, 0.4]),
        ("no_negative_predictions", [0, 1, 1, 0], [0.6, 0.7, 0.8, 0.9]),
        ("tied_scores", [0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]),
    ]
    results = [run_case(*case) for case in cases]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
