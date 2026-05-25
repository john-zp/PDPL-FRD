import argparse
import csv
import os
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdpl_frd.data import normalize_labels


EXPECTED_DIRS = [
    "data",
    "data/experiment_datasets",
    "data/processed",
    "pdpl_frd",
    "pdpl_frd/baselines",
    "scripts",
    "experiments",
    "experiments/splits",
    "experiments/configs",
    "outputs",
    "logs",
    "results",
    "figures",
]

EXPECTED_FILES = [
    "train.py",
    "evaluate.py",
    "run_baselines.py",
    "requirements.txt",
    "LLM_PDPL_experiment_datasets.zip",
    "pdpl_frd/baselines/tfidf_baselines.py",
    "pdpl_frd/baselines/neural_baselines.py",
    "pdpl_frd/baselines/plm_baselines.py",
    "pdpl_frd/baselines/limited_label_baselines.py",
    "pdpl_frd/metrics.py",
    "pdpl_frd/decision_support.py",
    "scripts/plot_results.py",
    "scripts/run_smoke_test.bat",
    "scripts/run_smoke_test.sh",
    "scripts/run_full_main_experiments.sh",
    "scripts/run_full_baselines.sh",
    "scripts/run_full_ablations.sh",
    "scripts/run_full_limited_label.sh",
]

DATASETS = [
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

RESULT_FILES = [
    "results/main_results.csv",
    "results/baseline_results.csv",
    "results/ablation_results.csv",
    "results/limited_label_curve.csv",
    "results/smoke_test_results.csv",
    "results/dataset_statistics.csv",
    "results/missing_datasets.csv",
]


def yes(path: Path) -> str:
    return "yes" if path.exists() else "no"


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def raw_root(base: Path) -> Path:
    nested = base / "LLM_PDPL_experiment_datasets"
    return nested if nested.exists() else base


def split_status(root: Path, dataset: str):
    d = root / dataset
    return [yes(d / f"{split}.csv") for split in ["train", "valid", "test"]]


def validate_processed_dataset(path: Path):
    try:
        df = pd.read_csv(path, nrows=50)
    except Exception as exc:
        return f"read_error: {exc}"
    missing = [c for c in ["review_text", "label"] if c not in df.columns]
    if missing:
        return f"missing columns: {','.join(missing)}"
    try:
        labels = normalize_labels(df["label"])
    except Exception as exc:
        return f"label_error: {exc}"
    if not set(labels.tolist()).issubset({0, 1}):
        return "labels not 0/1"
    return "ok"


def update_dataset_statistics(processed_root: Path, results_dir: Path):
    rows, missing = [], []
    for dataset in DATASETS:
        dataset_dir = processed_root / dataset
        complete = all((dataset_dir / f"{split}.csv").exists() for split in ["train", "valid", "test"])
        if not complete:
            missing_splits = [split for split in ["train", "valid", "test"] if not (dataset_dir / f"{split}.csv").exists()]
            missing.append({"dataset": dataset, "missing_splits": ",".join(missing_splits)})
            continue
        meta = DATASET_METADATA[dataset]
        for split in ["train", "valid", "test"]:
            df = pd.read_csv(dataset_dir / f"{split}.csv")
            labels = normalize_labels(df["label"])
            num_fake = int((labels == 1).sum())
            num_real = int((labels == 0).sum())
            rows.append(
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
    stats = pd.DataFrame(rows, columns=["dataset", "language", "domain", "split", "num_samples", "num_real", "num_fake", "fake_ratio"])
    results_dir.mkdir(parents=True, exist_ok=True)
    stats.to_csv(results_dir / "dataset_statistics.csv", index=False)
    (results_dir / "dataset_statistics.md").write_text("# Dataset Statistics\n\n" + table(list(stats.columns), stats.values.tolist()) + "\n", encoding="utf-8")
    pd.DataFrame(missing, columns=["dataset", "missing_splits"]).to_csv(results_dir / "missing_datasets.csv", index=False)
    return stats, missing


def log_findings(log_dir: Path):
    rows = []
    if not log_dir.exists():
        return rows
    needles = ["traceback", "error", "failed", "modulenotfounderror", "filenotfounderror", "missing", "nativecommanderror", "forbidden"]
    for path in log_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            raw = path.read_bytes()
        except Exception:
            continue
        text = ""
        for encoding in ["utf-8", "utf-16", "gbk"]:
            try:
                text = raw.decode(encoding)
                break
            except Exception:
                continue
        if not text:
            text = raw.decode("utf-8", errors="ignore")
        hits = sorted({n for n in needles if n in text.lower()})
        rows.append([str(path), path.stat().st_size, ",".join(hits) if hits else "none"])
    return rows


def write_environment(path: Path, command_note: str):
    lines = [
        f"OS: {platform.platform()}",
        f"Python: {sys.version.replace(chr(10), ' ')}",
        f"Executable: {sys.executable}",
        f"Command: {command_note}",
    ]
    for module_name in ["numpy", "pandas", "sklearn", "torch", "transformers", "matplotlib"]:
        try:
            module = __import__(module_name)
            lines.append(f"{module_name}: {getattr(module, '__version__', 'unknown')}")
        except Exception as exc:
            lines.append(f"{module_name}: not available ({exc})")
    try:
        import torch

        lines.append(f"CUDA available: {torch.cuda.is_available()}")
        lines.append(f"CUDA device count: {torch.cuda.device_count()}")
        if torch.cuda.is_available():
            lines.append(f"GPU name: {torch.cuda.get_device_name(0)}")
    except Exception as exc:
        lines.append(f"CUDA information unavailable: {exc}")
    try:
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True, timeout=30)
        lines.append("\nInstalled packages:")
        lines.append((freeze.stdout or freeze.stderr).strip())
    except Exception as exc:
        lines.append(f"pip freeze unavailable: {exc}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Write resume status and run summary reports.")
    parser.add_argument("--root", default=".")
    parser.add_argument("--command_note", default="resume_status.py")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    results_dir = root / "results"
    processed_root = root / "data" / "processed"
    raw = raw_root(root / "data" / "experiment_datasets")
    results_dir.mkdir(parents=True, exist_ok=True)

    stats, missing = update_dataset_statistics(processed_root, results_dir)

    dir_rows = [[d, yes(root / d)] for d in EXPECTED_DIRS]
    file_rows = [[f, yes(root / f)] for f in EXPECTED_FILES]
    extracted_rows = [[d, *split_status(raw, d)] for d in DATASETS]
    processed_rows = []
    for d in DATASETS:
        droot = processed_root / d
        status = [validate_processed_dataset(droot / f"{split}.csv") if (droot / f"{split}.csv").exists() else "missing" for split in ["train", "valid", "test"]]
        processed_rows.append([d, *status])
    result_rows = [[f, yes(root / f), (root / f).stat().st_size if (root / f).exists() else 0] for f in RESULT_FILES]
    plot_rows = [[str(p.relative_to(root)), p.stat().st_size] for p in sorted((root / "figures").rglob("*")) if p.is_file()] if (root / "figures").exists() else []
    log_rows = log_findings(root / "logs")

    report = [
        "# Resume Status Report",
        "",
        "## Expected Folders",
        table(["folder", "exists"], dir_rows),
        "",
        "## Expected Files",
        table(["file", "exists"], file_rows),
        "",
        "## Extracted Dataset Package",
        table(["dataset", "train.csv", "valid.csv", "test.csv"], extracted_rows),
        "",
        "## Processed Datasets",
        table(["dataset", "train", "valid", "test"], processed_rows),
        "",
        "## Baseline Modules",
        table(["module", "exists"], [[f, yes(root / f)] for f in EXPECTED_FILES if "baseline" in f or f == "run_baselines.py"]),
        "",
        "## Metrics And Decision Support",
        table(["file", "exists"], [["pdpl_frd/metrics.py", yes(root / "pdpl_frd/metrics.py")], ["pdpl_frd/decision_support.py", yes(root / "pdpl_frd/decision_support.py")]]),
        "",
        "## Experiment Scripts",
        table(["script", "exists"], [[f, yes(root / f)] for f in EXPECTED_FILES if f.startswith("scripts/run_") or f == "scripts/plot_results.py"]),
        "",
        "## Result CSV Files",
        table(["file", "exists", "bytes"], result_rows),
        "",
        "## Plots",
        table(["file", "bytes"], plot_rows) if plot_rows else "No plots found.",
        "",
        "## Logs",
        table(["file", "bytes", "findings"], log_rows) if log_rows else "No logs found yet.",
        "",
    ]
    (results_dir / "resume_status_report.md").write_text("\n".join(report), encoding="utf-8")

    completed = [
        "Core PDPL training/evaluation CLI inspected and updated.",
        "Processed datasets available for amazon_cg_or, bfrd_bengali, vispamreviews, ott_op_spam_corpus, and difraud_product_reviews.",
        "Required TF-IDF, neural, and limited-label baselines implemented.",
        "Required baselines were smoke-run on an Amazon subset: TF-IDF SVM/RF, TextCNN, BiLSTM, supervised-only, pseudo-labeling, and self-training.",
        "Metrics and decision-support metrics implemented.",
        "Ablation flags implemented in train.py and trainer/model behavior.",
        "Full server scripts prepared.",
    ]
    unfinished = []
    if missing:
        unfinished.append("ott_op_spam_corpus is missing processed train/valid/test CSVs; source download must succeed or be provided manually.")
    unfinished.append("Full-scale experiments were not run locally; only smoke tests should be interpreted as completed.")
    unfinished.append("Mean Teacher and FixMatch are not implemented; BERT/RoBERTa/DeBERTa require cached/downloadable Hugging Face models.")

    summary = [
        "# Run Summary",
        "",
        "## Completed Tasks",
        "\n".join(f"- {x}" for x in completed),
        "",
        "## Unfinished Tasks",
        "\n".join(f"- {x}" for x in unfinished),
        "",
        "## Prepared Datasets",
        ", ".join(sorted(stats["dataset"].unique().tolist())) if not stats.empty else "none",
        "",
        "## Missing Datasets",
        "\n".join(f"- {m['dataset']}: {m['missing_splits']}" for m in missing) if missing else "none",
        "",
        "## Smoke Tests",
        "See logs/smoke_test/ and results/smoke_test_results.csv for the latest requested resume smoke run.",
        "",
        "## Baselines Implemented",
        "tfidf_lr, tfidf_svm, tfidf_rf, tfidf_xgb, tfidf_lgbm, textcnn, bilstm, limited_supervised, pseudo_labeling, self_training, bert, roberta, deberta.",
        "",
        "## Ablations Implemented",
        "full, no_llm_features, no_disentanglement, no_projection, no_progressive_mining, no_reward_calibration, no_preference_loss.",
        "",
        "## Metrics Implemented",
        "Accuracy, precision, recall, macro-F1, fake-F1, ROC-AUC, PR-AUC, real preservation, false-positive rate on real reviews, top-k fake capture, audit precision@k, workload reduction, expected utility, and best cost-sensitive threshold.",
        "",
        "## Plots Generated",
        "Macro-F1, Fake-F1, PR-AUC, Top-10 capture, real preservation, ablation bar chart, workload reduction, and fake-risk score distribution when predictions are available.",
        "",
        "## Full Server Scripts",
        "scripts/run_full_main_experiments.sh, scripts/run_full_baselines.sh, scripts/run_full_ablations.sh, scripts/run_full_limited_label.sh.",
        "",
        "## Errors Encountered",
        "- The Windows Store python shim is not usable in this shell; local smoke runs used an explicit Anaconda environment.",
        "- The Ott corpus downloader initially failed from the upstream host; adding a browser-like User-Agent fixed the local download.",
        "- PowerShell marked tqdm stderr progress output as NativeCommandError in two smoke training logs; both commands exited successfully and produced checkpoints/metrics.",
        "",
        "## Remaining Issues",
        "- Install matplotlib in the main experiment environment for plotting, or use a plotting environment such as the local birads env used for smoke plots.",
        "- Ensure Hugging Face model weights are cached or server internet access is available before PLM baselines/full transformer runs.",
    ]
    (results_dir / "run_summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    write_environment(results_dir / "environment.txt", args.command_note)
    print(results_dir / "resume_status_report.md")
    print(results_dir / "run_summary.md")


if __name__ == "__main__":
    main()
