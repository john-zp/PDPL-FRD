"""Generate publication-ready result figures from completed experiments.

This script uses only completed full-run result CSVs and, when available,
full-run prediction CSVs. It intentionally ignores smoke-test outputs.
Figures are written both to the project figure directory and the Overleaf
figure directory.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DATASET_NAMES = {
    "amazon_cg_or": "Amazon CG/OR",
    "bfrd_bengali": "BFRD",
    "vispamreviews": "ViSpamReviews",
    "ott_op_spam_corpus": "Ott Corpus",
    "difraud_product_reviews": "DIFrauD-Product",
}

METHOD_NAMES = {
    "LLM-PDPL": "LLM-PDPL",
    "tfidf_lr": "TF-IDF LR",
    "tfidf_svm": "Linear SVM",
    "tfidf_rf": "Random Forest",
    "tfidf_xgb": "XGBoost",
    "tfidf_lgbm": "LightGBM",
    "textcnn": "TextCNN",
    "bilstm": "BiLSTM",
    "limited_supervised": "Supervised-only",
    "pseudo_labeling": "Pseudo-labeling",
    "self_training": "Self-training",
    "plm_bert-base-uncased": "BERT-base",
    "plm_roberta-base": "RoBERTa-base",
}

VARIANT_NAMES = {
    "full": "Full LLM-PDPL",
    "no_llm_features": "w/o LLM signals",
    "no_disentanglement": "w/o disentanglement",
    "no_projection": "w/o projection",
    "no_progressive_mining": "w/o progressive mining",
    "no_reward_calibration": "w/o reward calibration",
    "no_preference_loss": "w/o preference loss",
}

REPRESENTATIVE_METHODS = [
    "LLM-PDPL",
    "tfidf_lr",
    "tfidf_svm",
    "tfidf_rf",
    "textcnn",
    "bilstm",
    "limited_supervised",
    "pseudo_labeling",
    "self_training",
    "plm_roberta-base",
]

RATIO_MAIN = 0.20
RATIOS = [0.05, 0.10, 0.20, 0.40, 1.00]
AUDIT_BUDGETS = [5, 10, 20]
PALETTE = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#999999",
    "#F0E442",
]


def parse_args() -> argparse.Namespace:
    default_project = Path(__file__).resolve().parents[1]
    default_overleaf = Path(r"D:\overleaf\overleaf-dss")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, default=default_project)
    parser.add_argument("--overleaf_dir", type=Path, default=default_overleaf)
    parser.add_argument("--known_fake_ratio", type=float, default=RATIO_MAIN)
    parser.add_argument("--png_dpi", type=int, default=300)
    return parser.parse_args()


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def read_results(results_dir: Path) -> dict[str, pd.DataFrame]:
    files = {
        "main": "main_results.csv",
        "baseline": "baseline_results.csv",
        "ablation": "ablation_results.csv",
        "limited": "limited_label_curve.csv",
    }
    frames: dict[str, pd.DataFrame] = {}
    for key, name in files.items():
        path = results_dir / name
        if path.exists():
            df = pd.read_csv(path)
            if "known_fake_ratio" in df.columns:
                df["known_fake_ratio"] = df["known_fake_ratio"].astype(float).round(2)
            if "seed" in df.columns:
                df["seed"] = df["seed"].astype(int)
            frames[key] = df
        else:
            frames[key] = pd.DataFrame()
    return frames


def ensure_dirs(*dirs: Path) -> None:
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def save_figure(fig: plt.Figure, stem: str, project_fig_dir: Path, overleaf_fig_dir: Path, dpi: int) -> list[Path]:
    paths: list[Path] = []
    for out_dir in [project_fig_dir, overleaf_fig_dir]:
        ensure_dirs(out_dir)
        for ext in ["pdf", "png"]:
            path = out_dir / f"{stem}.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=dpi if ext == "png" else None)
            paths.append(path)
    return paths


def save_project_only(fig: plt.Figure, stem: str, project_fig_dir: Path, dpi: int) -> list[Path]:
    ensure_dirs(project_fig_dir)
    paths: list[Path] = []
    for ext in ["pdf", "png"]:
        path = project_fig_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi if ext == "png" else None)
        paths.append(path)
    return paths


def combine_main_baseline(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    parts = []
    if not frames["main"].empty:
        parts.append(frames["main"].copy())
    if not frames["baseline"].empty:
        parts.append(frames["baseline"].copy())
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def metric_summary(df: pd.DataFrame, metric: str, ratio: float, methods: Iterable[str] | None = None) -> pd.DataFrame:
    data = df[df["known_fake_ratio"].round(2) == round(ratio, 2)].copy()
    if methods is not None:
        data = data[data["method"].isin(list(methods))]
    if data.empty or metric not in data.columns:
        return pd.DataFrame()
    out = (
        data.groupby("method")[metric]
        .agg(["mean", "std", "count"])
        .reindex([m for m in (methods or data["method"].unique()) if m in data["method"].unique()])
        .reset_index()
    )
    return out


def choose_strongest_method(df: pd.DataFrame, candidates: list[str], metric: str = "macro_f1", ratio: float = RATIO_MAIN) -> str | None:
    summary = metric_summary(df, metric, ratio, candidates)
    if summary.empty:
        return None
    summary = summary.dropna(subset=["mean"])
    if summary.empty:
        return None
    return str(summary.sort_values("mean", ascending=False).iloc[0]["method"])


def pct(values: pd.Series | np.ndarray | list[float]) -> np.ndarray:
    return np.asarray(values, dtype=float) * 100.0


def method_label(method: str) -> str:
    return METHOD_NAMES.get(method, method)


def dataset_label(dataset: str) -> str:
    return DATASET_NAMES.get(dataset, dataset)


def add_value_labels(ax: plt.Axes, bars, fmt: str = "{:.1f}") -> None:
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.4, bar.get_y() + bar.get_height() / 2, fmt.format(width), va="center", fontsize=7)


def plot_overall_performance(combined: pd.DataFrame, out_dirs: tuple[Path, Path], dpi: int, manifest: list[dict]) -> None:
    methods = [m for m in REPRESENTATIVE_METHODS if m in combined["method"].unique()]
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    if data.empty:
        manifest.append({"figure": "fig_overall_performance", "status": "skipped", "reason": "No main/baseline data"})
        return
    summary = data.groupby("method")[["macro_f1", "fake_f1"]].agg(["mean", "std"]).reindex(methods)
    labels = [method_label(m) for m in methods]
    y = np.arange(len(methods))
    height = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    macro = pct(summary[("macro_f1", "mean")])
    fake = pct(summary[("fake_f1", "mean")])
    macro_err = pct(summary[("macro_f1", "std")].fillna(0))
    fake_err = pct(summary[("fake_f1", "std")].fillna(0))
    ax.barh(y - height / 2, macro, xerr=macro_err, height=height, color="#0072B2", alpha=0.90, label="Macro-F1", capsize=2)
    ax.barh(y + height / 2, fake, xerr=fake_err, height=height, color="#E69F00", alpha=0.90, label="Fake-F1", capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Score (%)")
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(1.01, 0.02), borderaxespad=0)
    ax.set_xlim(0, min(100, max(float(np.nanmax(macro)), float(np.nanmax(fake))) + 18))
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    paths = save_figure(fig, "fig_overall_performance", *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": "fig_overall_performance", "status": "generated", "source": "main_results.csv + baseline_results.csv", "metric": "macro_f1, fake_f1", "paths": "; ".join(map(str, paths))})


def plot_limited_curve(
    combined: pd.DataFrame,
    methods: list[str],
    metric: str,
    ylabel: str,
    stem: str,
    out_dirs: tuple[Path, Path],
    dpi: int,
    manifest: list[dict],
) -> None:
    if combined.empty or metric not in combined.columns:
        manifest.append({"figure": stem, "status": "skipped", "reason": f"Missing {metric}"})
        return
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    generated = False
    for idx, method in enumerate(methods):
        data = combined[combined["method"] == method]
        if data.empty:
            continue
        summary = data.groupby("known_fake_ratio")[metric].agg(["mean", "std"]).reindex(RATIOS)
        if summary["mean"].isna().all():
            continue
        color = PALETTE[idx % len(PALETTE)]
        ax.errorbar(
            [r * 100 for r in RATIOS],
            pct(summary["mean"]),
            yerr=pct(summary["std"].fillna(0)),
            marker="o",
            linewidth=1.8,
            capsize=2.5,
            label=method_label(method),
            color=color,
        )
        generated = True
    if not generated:
        manifest.append({"figure": stem, "status": "skipped", "reason": "No selected methods available"})
        plt.close(fig)
        return
    ax.set_xlabel("Known fake labels (%)")
    ax.set_ylabel(ylabel)
    ax.set_xticks([5, 10, 20, 40, 100])
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    fig.tight_layout()
    paths = save_figure(fig, stem, *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": stem, "status": "generated", "source": "main_results.csv + baseline_results.csv", "metric": metric, "paths": "; ".join(map(str, paths))})


def plot_ablation(ablation: pd.DataFrame, out_dirs: tuple[Path, Path], dpi: int, manifest: list[dict]) -> None:
    if ablation.empty:
        manifest.append({"figure": "fig_ablation_study", "status": "skipped", "reason": "Missing ablation_results.csv"})
        return
    data = ablation[ablation["known_fake_ratio"].round(2) == RATIO_MAIN]
    if data.empty:
        manifest.append({"figure": "fig_ablation_study", "status": "skipped", "reason": "No 20% ablation rows"})
        return
    variants = [v for v in VARIANT_NAMES if v in data["variant"].unique()]
    summary = data.groupby("variant")[["macro_f1", "fake_f1"]].agg(["mean", "std"]).reindex(variants)
    labels = [VARIANT_NAMES[v] for v in variants]
    y = np.arange(len(variants))
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.7), sharey=True)
    for ax, metric, title, color in [
        (axes[0], "macro_f1", "Macro-F1", "#0072B2"),
        (axes[1], "fake_f1", "Fake-F1", "#E69F00"),
    ]:
        means = pct(summary[(metric, "mean")])
        errs = pct(summary[(metric, "std")].fillna(0))
        ax.barh(y, means, xerr=errs, color=color, alpha=0.9, capsize=2)
        ax.set_title(title)
        ax.set_xlabel("Score (%)")
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
        ax.set_xlim(max(0, float(np.nanmin(means)) - 8), min(100, float(np.nanmax(means)) + 6))
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    fig.suptitle("Ablation study at 20% known fake labels", y=1.02, fontsize=10)
    fig.tight_layout()
    paths = save_figure(fig, "fig_ablation_study", *out_dirs, dpi)
    # Also create separate single-metric variants requested by the prompt.
    for metric, title, color, stem in [
        ("macro_f1", "Macro-F1", "#0072B2", "fig_ablation_macro_f1"),
        ("fake_f1", "Fake-F1", "#E69F00", "fig_ablation_fake_f1"),
    ]:
        fig_single, ax_single = plt.subplots(figsize=(5.8, 3.6))
        means = pct(summary[(metric, "mean")])
        errs = pct(summary[(metric, "std")].fillna(0))
        ax_single.barh(y, means, xerr=errs, color=color, alpha=0.9, capsize=2)
        ax_single.set_yticks(y)
        ax_single.set_yticklabels(labels)
        ax_single.invert_yaxis()
        ax_single.set_xlabel(f"{title} (%)")
        ax_single.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
        fig_single.tight_layout()
        save_figure(fig_single, stem, *out_dirs, dpi)
        plt.close(fig_single)
    plt.close(fig)
    manifest.append({"figure": "fig_ablation_study", "status": "generated", "source": "ablation_results.csv", "metric": "macro_f1, fake_f1", "paths": "; ".join(map(str, paths))})


def plot_topk_or_precision(
    combined: pd.DataFrame,
    methods: list[str],
    metrics: list[str],
    ylabel: str,
    stem: str,
    out_dirs: tuple[Path, Path],
    dpi: int,
    manifest: list[dict],
    include_random_capture: bool = False,
) -> None:
    missing = [m for m in metrics if m not in combined.columns]
    if missing:
        manifest.append({"figure": stem, "status": "skipped", "reason": f"Missing metrics {missing}"})
        return
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    if data.empty:
        manifest.append({"figure": stem, "status": "skipped", "reason": "No selected method rows"})
        return
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    for idx, method in enumerate(methods):
        if method not in data["method"].unique():
            continue
        means = data[data["method"] == method][metrics].mean()
        ax.plot(AUDIT_BUDGETS, pct(means.values), marker="o", linewidth=1.8, label=method_label(method), color=PALETTE[idx % len(PALETTE)])
    if include_random_capture:
        ax.plot(AUDIT_BUDGETS, AUDIT_BUDGETS, linestyle="--", linewidth=1.2, color="#666666", label="Random audit")
    ax.set_xlabel("Audit budget (% of reviews)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(AUDIT_BUDGETS)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    fig.tight_layout()
    paths = save_figure(fig, stem, *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": stem, "status": "generated", "source": "main_results.csv + baseline_results.csv", "metric": ", ".join(metrics), "paths": "; ".join(map(str, paths))})


def plot_tradeoff(combined: pd.DataFrame, methods: list[str], out_dirs: tuple[Path, Path], dpi: int, manifest: list[dict]) -> None:
    needed = ["fake_f1", "real_preservation_rate"]
    if any(m not in combined.columns for m in needed):
        manifest.append({"figure": "fig_preservation_detection_tradeoff", "status": "skipped", "reason": "Missing trade-off metrics"})
        return
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    if data.empty:
        manifest.append({"figure": "fig_preservation_detection_tradeoff", "status": "skipped", "reason": "No selected method rows"})
        return
    summary = data.groupby("method")[needed].mean().reindex([m for m in methods if m in data["method"].unique()])
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for idx, (method, row) in enumerate(summary.iterrows()):
        ax.scatter(row["fake_f1"] * 100, row["real_preservation_rate"] * 100, s=64, color=PALETTE[idx % len(PALETTE)], edgecolor="white", linewidth=0.8, label=method_label(method))
    ax.set_xlabel("Fake-F1 (%)")
    ax.set_ylabel("Real Review Preservation Rate (%)")
    ax.grid(color="#D9D9D9", linewidth=0.6, alpha=0.7)
    ax.legend(frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    paths = save_figure(fig, "fig_preservation_detection_tradeoff", *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": "fig_preservation_detection_tradeoff", "status": "generated", "source": "main_results.csv + baseline_results.csv", "metric": "fake_f1, real_preservation_rate", "paths": "; ".join(map(str, paths))})


def plot_bar_metric(
    combined: pd.DataFrame,
    methods: list[str],
    metric: str,
    ylabel: str,
    stem: str,
    out_dirs: tuple[Path, Path],
    dpi: int,
    manifest: list[dict],
    percent: bool = True,
) -> None:
    if metric not in combined.columns:
        manifest.append({"figure": stem, "status": "skipped", "reason": f"Missing {metric}"})
        return
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    if data.empty:
        manifest.append({"figure": stem, "status": "skipped", "reason": "No selected method rows"})
        return
    summary = data.groupby("method")[metric].agg(["mean", "std"]).reindex([m for m in methods if m in data["method"].unique()])
    labels = [method_label(m) for m in summary.index]
    values = pct(summary["mean"]) if percent else summary["mean"].values
    errors = pct(summary["std"].fillna(0)) if percent else summary["std"].fillna(0).values
    y = np.arange(len(summary))
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    bars = ax.barh(y, values, xerr=errors, color="#0072B2", alpha=0.9, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(ylabel)
    ax.grid(axis="x", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    add_value_labels(ax, bars, "{:.1f}" if percent else "{:.0f}")
    fig.tight_layout()
    paths = save_figure(fig, stem, *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": stem, "status": "generated", "source": "main_results.csv + baseline_results.csv", "metric": metric, "paths": "; ".join(map(str, paths))})


def plot_heatmap(combined: pd.DataFrame, methods: list[str], out_dirs: tuple[Path, Path], dpi: int, manifest: list[dict]) -> None:
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    if data.empty:
        manifest.append({"figure": "fig_dataset_method_heatmap", "status": "skipped", "reason": "No selected method rows"})
        return
    pivot = data.groupby(["dataset", "method"])["macro_f1"].mean().unstack("method")
    datasets = [d for d in DATASET_NAMES if d in pivot.index]
    methods_present = [m for m in methods if m in pivot.columns]
    pivot = pivot.reindex(index=datasets, columns=methods_present)
    values = pivot.values * 100
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    im = ax.imshow(values, cmap="Blues", vmin=np.nanmin(values) - 2, vmax=np.nanmax(values) + 2, aspect="auto")
    ax.set_xticks(np.arange(len(methods_present)))
    ax.set_xticklabels([method_label(m) for m in methods_present], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(datasets)))
    ax.set_yticklabels([dataset_label(d) for d in datasets])
    for i in range(len(datasets)):
        for j in range(len(methods_present)):
            val = values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7, color="#111111")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Macro-F1 (%)")
    fig.tight_layout()
    paths = save_figure(fig, "fig_dataset_method_heatmap", *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": "fig_dataset_method_heatmap", "status": "generated", "source": "main_results.csv + baseline_results.csv", "metric": "macro_f1", "paths": "; ".join(map(str, paths))})


def prediction_files(project_dir: Path, method: str, ratio: float) -> list[Path]:
    ratio_text = f"{ratio:.2f}"
    if method == "LLM-PDPL":
        files = list((project_dir / "outputs" / "main").glob("*/ratio_*_seed_*/test_predictions.csv"))
    else:
        files = list((project_dir / "outputs" / "baselines").glob(f"*/ratio_*_seed_*/{method}_predictions.csv"))
    selected = []
    for path in files:
        if "\\smoke" in str(path).lower() or "\\audit" in str(path).lower():
            continue
        match = re.search(r"ratio_(\d+\.\d+)_seed_", str(path))
        if match and round(float(match.group(1)), 2) == round(ratio, 2):
            selected.append(path)
    return sorted(selected)


def load_predictions(project_dir: Path, method: str, ratio: float, dataset: str | None = None) -> pd.DataFrame:
    files = prediction_files(project_dir, method, ratio)
    rows = []
    for path in files:
        parts = path.parts
        if "main" in parts:
            ds = parts[parts.index("main") + 1]
        elif "baselines" in parts:
            ds = parts[parts.index("baselines") + 1]
        else:
            ds = ""
        if dataset is not None and ds != dataset:
            continue
        df = pd.read_csv(path)
        if {"y_true", "y_score", "y_pred"}.issubset(df.columns):
            df = df[["y_true", "y_score", "y_pred"]].copy()
            df["dataset"] = ds
            df["method"] = method
            rows.append(df)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y = y_true[order]
    positives = np.sum(y == 1)
    negatives = np.sum(y == 0)
    if positives == 0 or negatives == 0:
        return np.array([]), np.array([])
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    tpr = np.r_[0, tp / positives, 1]
    fpr = np.r_[0, fp / negatives, 1]
    return fpr, tpr


def pr_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y = y_true[order]
    positives = np.sum(y == 1)
    if positives == 0:
        return np.array([]), np.array([])
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    recall = tp / positives
    precision = tp / np.maximum(tp + fp, 1)
    return np.r_[0, recall], np.r_[1, precision]


def plot_risk_distribution(project_dir: Path, out_dirs: tuple[Path, Path], dpi: int, manifest: list[dict]) -> None:
    methods = ["LLM-PDPL", "plm_roberta-base"]
    pred_frames = [load_predictions(project_dir, method, RATIO_MAIN) for method in methods]
    if any(df.empty for df in pred_frames):
        manifest.append({"figure": "fig_risk_score_distribution", "status": "skipped", "reason": "Full prediction-level files unavailable for LLM-PDPL and RoBERTa"})
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    bins = np.linspace(0, 1, 31)
    for ax, method, df in zip(axes, methods, pred_frames):
        real = df[df["y_true"] == 0]["y_score"].astype(float)
        fake = df[df["y_true"] == 1]["y_score"].astype(float)
        ax.hist(real, bins=bins, density=True, alpha=0.62, color="#56B4E9", label="Genuine")
        ax.hist(fake, bins=bins, density=True, alpha=0.62, color="#D55E00", label="Fake")
        ax.set_title(method_label(method))
        ax.set_xlabel("Predicted fake-risk score")
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
    axes[0].set_ylabel("Density")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.16), ncol=2)
    fig.tight_layout()
    paths = save_figure(fig, "fig_risk_score_distribution", *out_dirs, dpi)
    plt.close(fig)
    manifest.append({"figure": "fig_risk_score_distribution", "status": "generated", "source": "outputs/main + outputs/baselines prediction CSVs", "metric": "y_score by y_true", "paths": "; ".join(map(str, paths))})


def plot_appendix_limited_by_dataset(
    combined: pd.DataFrame,
    methods: list[str],
    metric: str,
    ylabel: str,
    stem: str,
    appendix_dir: Path,
    dpi: int,
    manifest: list[dict],
) -> None:
    datasets = [d for d in DATASET_NAMES if d in combined["dataset"].unique()]
    if not datasets:
        manifest.append({"figure": stem, "status": "skipped", "reason": "No datasets"})
        return
    fig, axes = plt.subplots(2, 3, figsize=(9.2, 5.3), sharex=True, sharey=False)
    axes_flat = axes.ravel()
    for ax, dataset in zip(axes_flat, datasets):
        data_ds = combined[combined["dataset"] == dataset]
        for idx, method in enumerate(methods):
            data_m = data_ds[data_ds["method"] == method]
            if data_m.empty:
                continue
            summary = data_m.groupby("known_fake_ratio")[metric].agg(["mean", "std"]).reindex(RATIOS)
            if summary["mean"].isna().all():
                continue
            ax.errorbar([r * 100 for r in RATIOS], pct(summary["mean"]), yerr=pct(summary["std"].fillna(0)), marker="o", linewidth=1.4, capsize=2, color=PALETTE[idx % len(PALETTE)], label=method_label(method))
        ax.set_title(dataset_label(dataset))
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.5, alpha=0.7)
        ax.set_xticks([5, 10, 20, 40, 100])
    axes_flat[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1, :2]:
        ax.set_xlabel("Known fake labels (%)")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    paths = save_project_only(fig, stem, appendix_dir, dpi)
    plt.close(fig)
    manifest.append({"figure": stem, "status": "generated_appendix", "source": "main_results.csv + baseline_results.csv", "metric": metric, "paths": "; ".join(map(str, paths))})


def plot_appendix_ablation_by_dataset(ablation: pd.DataFrame, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    data = ablation[ablation["known_fake_ratio"].round(2) == RATIO_MAIN]
    if data.empty:
        manifest.append({"figure": "app_ablation_by_dataset_macro_f1", "status": "skipped", "reason": "No ablation data"})
        return
    datasets = [d for d in DATASET_NAMES if d in data["dataset"].unique()]
    variants = [v for v in VARIANT_NAMES if v in data["variant"].unique()]
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.3), sharex=False)
    axes_flat = axes.ravel()
    for ax, dataset in zip(axes_flat, datasets):
        ds = data[data["dataset"] == dataset]
        means = ds.groupby("variant")["macro_f1"].mean().reindex(variants) * 100
        ax.barh(np.arange(len(variants)), means.values, color="#0072B2", alpha=0.9)
        ax.set_title(dataset_label(dataset))
        ax.set_yticks(np.arange(len(variants)))
        ax.set_yticklabels([VARIANT_NAMES[v].replace("w/o ", "-") for v in variants], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("Macro-F1 (%)")
        ax.grid(axis="x", color="#D9D9D9", linewidth=0.5, alpha=0.7)
    axes_flat[-1].axis("off")
    fig.tight_layout()
    paths = save_project_only(fig, "app_ablation_by_dataset_macro_f1", appendix_dir, dpi)
    plt.close(fig)
    manifest.append({"figure": "app_ablation_by_dataset_macro_f1", "status": "generated_appendix", "source": "ablation_results.csv", "metric": "macro_f1", "paths": "; ".join(map(str, paths))})


def plot_confusion_matrices(project_dir: Path, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    datasets = list(DATASET_NAMES)
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.2))
    axes_flat = axes.ravel()
    generated = False
    for ax, dataset in zip(axes_flat, datasets):
        df = load_predictions(project_dir, "LLM-PDPL", RATIO_MAIN, dataset)
        if df.empty:
            ax.axis("off")
            continue
        y_true = df["y_true"].astype(int).values
        y_pred = df["y_pred"].astype(int).values
        cm = np.array(
            [
                [np.sum((y_true == 0) & (y_pred == 0)), np.sum((y_true == 0) & (y_pred == 1))],
                [np.sum((y_true == 1) & (y_pred == 0)), np.sum((y_true == 1) & (y_pred == 1))],
            ]
        )
        im = ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=8)
        ax.set_title(dataset_label(dataset))
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Pred real", "Pred fake"], rotation=20, ha="right")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Real", "Fake"])
        generated = True
    axes_flat[-1].axis("off")
    fig.tight_layout()
    if generated:
        paths = save_project_only(fig, "app_confusion_matrices_llm_pdpl", appendix_dir, dpi)
        manifest.append({"figure": "app_confusion_matrices_llm_pdpl", "status": "generated_appendix", "source": "outputs/main prediction CSVs", "metric": "confusion matrix", "paths": "; ".join(map(str, paths))})
    else:
        manifest.append({"figure": "app_confusion_matrices_llm_pdpl", "status": "skipped", "reason": "No full LLM-PDPL prediction files"})
    plt.close(fig)


def plot_roc_pr_appendix(project_dir: Path, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    methods = ["LLM-PDPL", "plm_roberta-base"]
    datasets = list(DATASET_NAMES)
    for curve_kind in ["roc", "pr"]:
        fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.2))
        axes_flat = axes.ravel()
        generated = False
        for ax, dataset in zip(axes_flat, datasets):
            for idx, method in enumerate(methods):
                df = load_predictions(project_dir, method, RATIO_MAIN, dataset)
                if df.empty:
                    continue
                y_true = df["y_true"].astype(int).values
                y_score = df["y_score"].astype(float).values
                if curve_kind == "roc":
                    x, y = roc_curve_np(y_true, y_score)
                    xlabel, ylabel = "False positive rate", "True positive rate"
                else:
                    x, y = pr_curve_np(y_true, y_score)
                    xlabel, ylabel = "Recall", "Precision"
                if len(x) == 0:
                    continue
                ax.plot(x, y, linewidth=1.5, label=method_label(method), color=PALETTE[idx])
                generated = True
            ax.set_title(dataset_label(dataset))
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(color="#D9D9D9", linewidth=0.5, alpha=0.7)
        axes_flat[-1].axis("off")
        handles, labels = axes_flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.03))
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        stem = "app_roc_curves_selected" if curve_kind == "roc" else "app_pr_curves_selected"
        if generated:
            paths = save_project_only(fig, stem, appendix_dir, dpi)
            manifest.append({"figure": stem, "status": "generated_appendix", "source": "outputs/main + outputs/baselines prediction CSVs", "metric": curve_kind.upper(), "paths": "; ".join(map(str, paths))})
        else:
            manifest.append({"figure": stem, "status": "skipped", "reason": "No full prediction files"})
        plt.close(fig)


def write_manifest(manifest: list[dict], project_dir: Path) -> None:
    path = project_dir / "results" / "paper_result_figures_manifest.csv"
    keys = sorted({key for row in manifest for key in row})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(manifest)


def main() -> None:
    args = parse_args()
    project_dir = args.project_dir
    overleaf_dir = args.overleaf_dir
    results_dir = project_dir / "results"
    project_fig_dir = project_dir / "figures" / "paper_result_figures"
    overleaf_fig_dir = overleaf_dir / "figs"
    appendix_dir = overleaf_fig_dir / "appendix"
    ensure_dirs(project_fig_dir, overleaf_fig_dir, appendix_dir)
    set_style()

    frames = read_results(results_dir)
    combined = combine_main_baseline(frames)
    manifest: list[dict] = []
    if combined.empty:
        manifest.append({"figure": "all", "status": "skipped", "reason": "Missing main and baseline results"})
        write_manifest(manifest, project_dir)
        return

    best_traditional = choose_strongest_method(combined, ["tfidf_lr", "tfidf_svm", "tfidf_rf", "tfidf_xgb", "tfidf_lgbm"])
    best_neural = choose_strongest_method(combined, ["textcnn", "bilstm"])
    best_semi = choose_strongest_method(combined, ["pseudo_labeling", "self_training"])
    best_plm = choose_strongest_method(combined, ["plm_bert-base-uncased", "plm_roberta-base"])
    selected_curve_methods = ["LLM-PDPL"] + [m for m in [best_traditional, best_neural, best_semi, best_plm] if m]
    selected_curve_methods = list(dict.fromkeys(selected_curve_methods))
    selected_moderation_methods = list(dict.fromkeys(["LLM-PDPL", best_plm or "", "limited_supervised", best_traditional or "", best_semi or ""]))
    selected_moderation_methods = [m for m in selected_moderation_methods if m]
    selected_tradeoff_methods = ["LLM-PDPL", "plm_roberta-base", "tfidf_lr", "textcnn", "bilstm", "self_training"]

    out_dirs = (project_fig_dir, overleaf_fig_dir)
    plot_overall_performance(combined, out_dirs, args.png_dpi, manifest)
    plot_limited_curve(combined, selected_curve_methods, "macro_f1", "Macro-F1 (%)", "fig_limited_label_macro_f1", out_dirs, args.png_dpi, manifest)
    plot_limited_curve(combined, selected_curve_methods, "fake_f1", "Fake-F1 (%)", "fig_limited_label_fake_f1", out_dirs, args.png_dpi, manifest)
    plot_limited_curve(combined, selected_curve_methods, "pr_auc", "PR-AUC (%)", "fig_limited_label_prauc", out_dirs, args.png_dpi, manifest)
    plot_ablation(frames["ablation"], out_dirs, args.png_dpi, manifest)
    plot_topk_or_precision(combined, selected_moderation_methods, ["top5_fake_capture", "top10_fake_capture", "top20_fake_capture"], "Fake capture rate (%)", "fig_topk_audit_curve", out_dirs, args.png_dpi, manifest, include_random_capture=True)
    plot_topk_or_precision(combined, selected_moderation_methods, ["audit_precision_5", "audit_precision_10", "audit_precision_20"], "Audit precision (%)", "fig_audit_precision_curve", out_dirs, args.png_dpi, manifest)
    plot_tradeoff(combined, selected_tradeoff_methods, out_dirs, args.png_dpi, manifest)
    plot_bar_metric(combined, selected_moderation_methods, "workload_reduction", "Workload reduction (%)", "fig_workload_reduction", out_dirs, args.png_dpi, manifest, percent=True)
    plot_bar_metric(combined, selected_moderation_methods, "expected_utility", "Expected moderation utility", "fig_expected_utility", out_dirs, args.png_dpi, manifest, percent=False)
    plot_risk_distribution(project_dir, out_dirs, args.png_dpi, manifest)
    plot_heatmap(combined, selected_tradeoff_methods, out_dirs, args.png_dpi, manifest)

    plot_appendix_limited_by_dataset(combined, selected_curve_methods, "macro_f1", "Macro-F1 (%)", "app_limited_label_macro_f1_by_dataset", appendix_dir, args.png_dpi, manifest)
    plot_appendix_limited_by_dataset(combined, selected_curve_methods, "fake_f1", "Fake-F1 (%)", "app_limited_label_fake_f1_by_dataset", appendix_dir, args.png_dpi, manifest)
    plot_appendix_limited_by_dataset(combined, selected_curve_methods, "pr_auc", "PR-AUC (%)", "app_limited_label_prauc_by_dataset", appendix_dir, args.png_dpi, manifest)
    plot_appendix_ablation_by_dataset(frames["ablation"], appendix_dir, args.png_dpi, manifest)
    plot_confusion_matrices(project_dir, appendix_dir, args.png_dpi, manifest)
    plot_roc_pr_appendix(project_dir, appendix_dir, args.png_dpi, manifest)

    write_manifest(manifest, project_dir)
    generated = sum(1 for row in manifest if str(row.get("status", "")).startswith("generated"))
    skipped = sum(1 for row in manifest if row.get("status") == "skipped")
    print(f"Generated {generated} figure entries; skipped {skipped}.")
    print(f"Manifest: {project_dir / 'results' / 'paper_result_figures_manifest.csv'}")


if __name__ == "__main__":
    main()
