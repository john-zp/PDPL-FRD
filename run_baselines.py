import argparse
import os

import numpy as np
import pandas as pd

from pdpl_frd.baselines.limited_label_baselines import run_limited_label_baseline
from pdpl_frd.baselines.neural_baselines import run_neural_baseline
from pdpl_frd.baselines.plm_baselines import run_plm_baseline
from pdpl_frd.baselines.tfidf_baselines import run_tfidf_baseline
from pdpl_frd.data import _limit_df, normalize_labels, save_known_fake_split, select_known_fake_indices
from pdpl_frd.metrics import RESULT_METRIC_COLUMNS, metrics_for_result_row
from pdpl_frd.utils import append_csv_row, ensure_dir, set_seed


DEFAULT_BASELINES = [
    "tfidf_lr",
    "tfidf_svm",
    "tfidf_rf",
    "tfidf_xgb",
    "tfidf_lgbm",
    "textcnn",
    "bilstm",
    "limited_supervised",
    "pseudo_labeling",
    "self_training",
]

PLM_MODELS = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "deberta": "microsoft/deberta-v3-base",
}


def load_split(data_dir, split):
    path = os.path.join(data_dir, f"{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_csv(path)
    if "review_text" not in df.columns or "label" not in df.columns:
        raise ValueError(f"{path} must contain review_text,label")
    df = df.dropna(subset=["review_text", "label"]).reset_index(drop=True)
    df["review_text"] = df["review_text"].astype(str)
    df["label"] = normalize_labels(df["label"])
    return df


def supervised_subset(train_df, known_fake_indices):
    known_fake = set(int(i) for i in known_fake_indices)
    labels = train_df["label"].values.astype(int)
    mask = np.asarray([(label == 0) or (i in known_fake) for i, label in enumerate(labels)], dtype=bool)
    return train_df.loc[mask].reset_index(drop=True)


def append_result(path, dataset, method, ratio, seed, metrics):
    row = {
        "dataset": dataset,
        "method": method,
        "known_fake_ratio": ratio,
        "seed": seed,
        **metrics_for_result_row(metrics),
    }
    append_csv_row(row, path, ["dataset", "method", "known_fake_ratio", "seed", *RESULT_METRIC_COLUMNS])


def append_limited_curve(path, dataset, method, ratio, seed, metrics):
    row = {
        "dataset": dataset,
        "method": method,
        "known_fake_ratio": ratio,
        "seed": seed,
        "macro_f1": metrics.get("macro_f1", float("nan")),
        "fake_f1": metrics.get("fake_f1", float("nan")),
        "pr_auc": metrics.get("pr_auc", float("nan")),
        "top10_fake_capture": metrics.get("top10_fake_capture", float("nan")),
        "real_preservation_rate": metrics.get("real_preservation_rate", float("nan")),
    }
    append_csv_row(
        row,
        path,
        ["dataset", "method", "known_fake_ratio", "seed", "macro_f1", "fake_f1", "pr_auc", "top10_fake_capture", "real_preservation_rate"],
    )


def save_predictions(path, y_true, y_score, y_pred):
    ensure_dir(os.path.dirname(path) or ".")
    pd.DataFrame({"y_true": np.asarray(y_true).astype(int), "y_score": y_score, "y_pred": y_pred}).to_csv(path, index=False)


def parse_args():
    p = argparse.ArgumentParser(description="Run fake-review detection baselines.")
    p.add_argument("--data_dir", required=True)
    p.add_argument("--dataset_name", default=None)
    p.add_argument("--output_dir", default="outputs/baselines")
    p.add_argument("--result_file", default="results/baseline_results.csv")
    p.add_argument("--limited_curve_file", default="results/limited_label_curve.csv")
    p.add_argument("--split_dir", default="experiments/splits")
    p.add_argument("--baselines", nargs="+", default=DEFAULT_BASELINES)
    p.add_argument("--known_fake_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--device", default=None)
    p.add_argument("--plm_model", default=None)
    p.add_argument("--plm_local_files_only", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    ensure_dir(args.output_dir)
    dataset = args.dataset_name or os.path.basename(os.path.normpath(args.data_dir))
    out_dir = os.path.join(args.output_dir, dataset, f"ratio_{args.known_fake_ratio:.2f}_seed_{args.seed}")
    ensure_dir(out_dir)

    train_df = load_split(args.data_dir, "train")
    test_df = load_split(args.data_dir, "test")
    train_df = _limit_df(train_df, "label", args.max_train_samples, args.seed)
    test_df = _limit_df(test_df, "label", args.max_test_samples, args.seed)
    known_fake = select_known_fake_indices(train_df["label"].values, args.known_fake_ratio, args.seed)
    split_suffix = f"_max_train_{args.max_train_samples}" if args.max_train_samples is not None else ""
    split_path = os.path.join(args.split_dir, dataset, f"known_fake_ratio_{args.known_fake_ratio:.2f}_seed_{args.seed}{split_suffix}.json")
    save_known_fake_split(split_path, train_df["label"].values, known_fake, args.known_fake_ratio, args.seed)
    sup_df = supervised_subset(train_df, known_fake)

    failures = []
    for method in args.baselines:
        method_key = method.lower()
        try:
            prediction_name = method_key
            if method_key in {"bert", "roberta", "deberta", "plm"}:
                model_name = args.plm_model or PLM_MODELS.get(method_key, "bert-base-uncased")
                prediction_name = f"plm_{model_name}".replace("/", "_")
            pred_path = os.path.join(out_dir, f"{prediction_name}_predictions.csv")
            if args.skip_existing and os.path.exists(pred_path):
                print(f"skipped {method_key}: existing predictions at {pred_path}")
                continue
            if method_key.startswith("tfidf_"):
                metrics, y_score, y_pred = run_tfidf_baseline(
                    sup_df["review_text"].tolist(),
                    sup_df["label"].values,
                    test_df["review_text"].tolist(),
                    test_df["label"].values,
                    method_key,
                    seed=args.seed,
                )
            elif method_key in {"textcnn", "bilstm"}:
                metrics, y_score, y_pred = run_neural_baseline(
                    sup_df["review_text"].tolist(),
                    sup_df["label"].values,
                    test_df["review_text"].tolist(),
                    test_df["label"].values,
                    method_key,
                    seed=args.seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                    device=args.device,
                )
            elif method_key in {"limited_supervised", "pseudo_labeling", "self_training"}:
                metrics, y_score, y_pred = run_limited_label_baseline(
                    train_df["review_text"].tolist(),
                    train_df["label"].values,
                    known_fake,
                    test_df["review_text"].tolist(),
                    test_df["label"].values,
                    method_key,
                    seed=args.seed,
                )
                append_limited_curve(args.limited_curve_file, dataset, method_key, args.known_fake_ratio, args.seed, metrics)
            elif method_key in {"bert", "roberta", "deberta", "plm"}:
                model_name = args.plm_model or PLM_MODELS.get(method_key, "bert-base-uncased")
                metrics, y_score, y_pred = run_plm_baseline(
                    sup_df["review_text"].tolist(),
                    sup_df["label"].values,
                    test_df["review_text"].tolist(),
                    test_df["label"].values,
                    model_name=model_name,
                    seed=args.seed,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    max_length=args.max_length,
                    device=args.device,
                    local_files_only=args.plm_local_files_only,
                )
                method_key = f"plm_{model_name}"
                prediction_name = method_key.replace("/", "_")
            else:
                raise ValueError(f"Unknown baseline {method}")

            append_result(args.result_file, dataset, method_key, args.known_fake_ratio, args.seed, metrics)
            save_predictions(os.path.join(out_dir, f"{prediction_name}_predictions.csv"), test_df["label"].values, y_score, y_pred)
            print(f"completed {method_key}: macro_f1={metrics.get('macro_f1'):.4f}")
        except Exception as exc:
            failures.append({"dataset": dataset, "method": method, "error": str(exc)})
            print(f"failed {method}: {exc}")

    if failures:
        pd.DataFrame(failures).to_csv(os.path.join(out_dir, "failed_baselines.csv"), index=False)


if __name__ == "__main__":
    main()
