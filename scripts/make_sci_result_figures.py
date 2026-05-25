"""Generate SCI/SSCI-style experimental result figures.

The script uses completed full server results only:
- results/main_results.csv
- results/baseline_results.csv
- results/ablation_results.csv
- full prediction CSVs under outputs/main and outputs/baselines

Smoke-test and audit-smoke files are intentionally ignored.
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


DATASETS = [
    "amazon_cg_or",
    "bfrd_bengali",
    "vispamreviews",
    "ott_op_spam_corpus",
    "difraud_product_reviews",
]

DATASET_NAMES = {
    "amazon_cg_or": "Amazon CG/OR",
    "bfrd_bengali": "BFRD",
    "vispamreviews": "ViSpamReviews",
    "ott_op_spam_corpus": "Ott Corpus",
    "difraud_product_reviews": "DIFrauD-Product",
}

METHOD_NAMES = {
    "LLM-PDPL": "LLM-PDPL",
    "plm_roberta-base": "RoBERTa-base",
    "plm_bert-base-uncased": "BERT-base",
    "tfidf_lr": "TF-IDF+LR",
    "tfidf_svm": "Linear SVM",
    "tfidf_rf": "Random Forest",
    "textcnn": "TextCNN",
    "bilstm": "BiLSTM",
    "limited_supervised": "Supervised-only",
    "pseudo_labeling": "Pseudo-labeling",
    "self_training": "Self-training",
    "tfidf_xgb": "XGBoost",
    "tfidf_lgbm": "LightGBM",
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

RATIOS = [0.05, 0.10, 0.20, 0.40, 1.00]
RATIO_MAIN = 0.20
AUDIT_BUDGETS = [5, 10, 20]

# Okabe-Ito plus neutral tones.
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "gray": "#6E6E6E",
    "light_gray": "#D9D9D9",
}

METHOD_COLORS = {
    "LLM-PDPL": COLORS["blue"],
    "plm_roberta-base": COLORS["orange"],
    "plm_bert-base-uncased": COLORS["purple"],
    "tfidf_lr": COLORS["green"],
    "tfidf_svm": COLORS["green"],
    "tfidf_rf": COLORS["green"],
    "textcnn": COLORS["vermillion"],
    "bilstm": COLORS["sky"],
    "limited_supervised": COLORS["gray"],
    "pseudo_labeling": COLORS["purple"],
    "self_training": COLORS["yellow"],
}


def parse_args() -> argparse.Namespace:
    project = Path(__file__).resolve().parents[1]
    overleaf = Path(r"D:\overleaf\overleaf-dss")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_dir", type=Path, default=project)
    parser.add_argument("--overleaf_dir", type=Path, default=overleaf)
    parser.add_argument("--png_dpi", type=int, default=300)
    return parser.parse_args()


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.labelsize": 8.8,
            "axes.titlesize": 9.5,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def ensure_dirs(*paths: Path) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "known_fake_ratio" in df.columns:
        df["known_fake_ratio"] = df["known_fake_ratio"].astype(float).round(2)
    if "seed" in df.columns:
        df["seed"] = df["seed"].astype(int)
    return df


def read_all(project_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    results = project_dir / "results"
    main = read_csv(results / "main_results.csv")
    baseline = read_csv(results / "baseline_results.csv")
    ablation = read_csv(results / "ablation_results.csv")
    limited = read_csv(results / "limited_label_curve.csv")
    combined = pd.concat([main, baseline], ignore_index=True)
    return combined, ablation, limited, main


def method_label(method: str) -> str:
    return METHOD_NAMES.get(method, method)


def dataset_label(dataset: str) -> str:
    return DATASET_NAMES.get(dataset, dataset)


def save_fig(fig: plt.Figure, stem: str, project_fig_dir: Path, overleaf_fig_dir: Path, dpi: int) -> list[Path]:
    paths: list[Path] = []
    for out_dir in [project_fig_dir, overleaf_fig_dir]:
        ensure_dirs(out_dir)
        for ext in ["pdf", "png"]:
            path = out_dir / f"{stem}.{ext}"
            fig.savefig(path, bbox_inches="tight", dpi=dpi if ext == "png" else None)
            paths.append(path)
    return paths


def save_appendix(fig: plt.Figure, stem: str, appendix_dir: Path, dpi: int) -> list[Path]:
    ensure_dirs(appendix_dir)
    paths: list[Path] = []
    for ext in ["pdf", "png"]:
        path = appendix_dir / f"{stem}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=dpi if ext == "png" else None)
        paths.append(path)
    return paths


def pct(values: Iterable[float]) -> np.ndarray:
    return np.asarray(values, dtype=float) * 100.0


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


def subtle_grid(ax: plt.Axes, axis: str = "y") -> None:
    ax.grid(axis=axis, color=COLORS["light_gray"], linewidth=0.45, alpha=0.65)
    ax.set_axisbelow(True)


def manifest_row(
    figure_file: str,
    source_file: str,
    metric: str,
    datasets: Iterable[str],
    methods: Iterable[str],
    aggregation: str,
    inserted_recommended: str,
    notes: str,
) -> dict[str, str]:
    return {
        "figure_file": figure_file,
        "source_file": source_file,
        "metric": metric,
        "datasets": "; ".join(dataset_label(d) for d in datasets),
        "methods": "; ".join(method_label(m) for m in methods),
        "aggregation": aggregation,
        "inserted_recommended": inserted_recommended,
        "notes": notes,
    }


def choose_best(combined: pd.DataFrame, candidates: list[str], metric: str = "macro_f1") -> str | None:
    data = combined[
        (combined["known_fake_ratio"].round(2) == RATIO_MAIN)
        & (combined["method"].isin(candidates))
    ]
    if data.empty:
        return None
    means = data.groupby("method")[metric].mean().dropna()
    if means.empty:
        return None
    return str(means.sort_values(ascending=False).index[0])


def selected_methods(combined: pd.DataFrame) -> dict[str, list[str] | str | None]:
    best_trad = choose_best(combined, ["tfidf_lr", "tfidf_svm", "tfidf_rf", "tfidf_xgb", "tfidf_lgbm"])
    best_neural = choose_best(combined, ["textcnn", "bilstm"])
    best_semi = choose_best(combined, ["pseudo_labeling", "self_training"])
    best_plm = choose_best(combined, ["plm_bert-base-uncased", "plm_roberta-base"])
    overall = ["LLM-PDPL", "plm_roberta-base", "tfidf_lr", "textcnn", "bilstm", "pseudo_labeling", "self_training"]
    overall = [m for m in overall if m in combined["method"].unique()]
    curves = ["LLM-PDPL"] + [m for m in [best_plm, best_trad, best_semi] if m]
    curves = list(dict.fromkeys([m for m in curves if m in combined["method"].unique()]))
    utility = ["LLM-PDPL"] + [m for m in [best_plm, best_trad, best_semi] if m]
    utility = list(dict.fromkeys([m for m in utility if m in combined["method"].unique()]))
    heatmap = ["LLM-PDPL", "plm_roberta-base", "plm_bert-base-uncased", "tfidf_lr", "textcnn", "bilstm", "self_training"]
    heatmap = [m for m in heatmap if m in combined["method"].unique()]
    return {
        "best_trad": best_trad,
        "best_neural": best_neural,
        "best_semi": best_semi,
        "best_plm": best_plm,
        "overall": overall,
        "curves": curves,
        "utility": utility,
        "heatmap": heatmap,
    }


def plot_overall_dotplot(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    metrics = [("macro_f1", "Macro-F1"), ("fake_f1", "Fake-F1"), ("pr_auc", "PR-AUC"), ("roc_auc", "ROC-AUC")]
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    summary = data.groupby("method")[[m[0] for m in metrics]].agg(["mean", "std"]).reindex(methods)
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 3.8), sharey=True)
    for i, (metric, title) in enumerate(metrics):
        ax = axes[i]
        means = pct(summary[(metric, "mean")])
        errs = pct(summary[(metric, "std")].fillna(0))
        for j, method in enumerate(methods):
            color = METHOD_COLORS.get(method, COLORS["gray"])
            marker = "D" if method == "LLM-PDPL" else "o"
            size = 38 if method == "LLM-PDPL" else 28
            ax.errorbar(means[j], y[j], xerr=errs[j], fmt=marker, color=color, ecolor="#333333", elinewidth=0.75, capsize=2, markersize=math.sqrt(size), markeredgecolor="black" if method == "LLM-PDPL" else "white", markeredgewidth=0.7)
        ax.set_title(title)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Score (%)")
        subtle_grid(ax, "x")
        if i == 0:
            ax.set_yticks(y)
            ax.set_yticklabels([method_label(m) for m in methods])
            ax.invert_yaxis()
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        add_panel_label(ax, chr(ord("a") + i))
    fig.tight_layout(w_pad=0.8)
    save_fig(fig, "fig_sci_overall_performance_dotplot", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_overall_performance_dotplot.pdf", "main_results.csv; baseline_results.csv", "Macro-F1; Fake-F1; PR-AUC; ROC-AUC", DATASETS, methods, "Mean and standard deviation across dataset-seed test results at 20% known fake labels.", "main", "Compact multi-metric dot plot; LLM-PDPL uses a diamond marker."))


def plot_limited_curves(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    metrics = [("macro_f1", "Macro-F1 (%)"), ("fake_f1", "Fake-F1 (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    x = np.array([r * 100 for r in RATIOS])
    for ax, (metric, ylabel), panel in zip(axes, metrics, ["a", "b"]):
        for method in methods:
            data = combined[combined["method"] == method]
            summary = data.groupby("known_fake_ratio")[metric].agg(["mean", "std"]).reindex(RATIOS)
            if summary["mean"].isna().all():
                continue
            mean = pct(summary["mean"])
            std = pct(summary["std"].fillna(0))
            color = METHOD_COLORS.get(method, COLORS["gray"])
            ax.plot(x, mean, marker="D" if method == "LLM-PDPL" else "o", linewidth=2.0 if method == "LLM-PDPL" else 1.4, markersize=4.2, color=color, label=method_label(method))
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        ax.set_xlabel("Known fake labels (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        subtle_grid(ax, "y")
        add_panel_label(ax, panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=min(4, len(labels)), loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_fig(fig, "fig_sci_limited_label_curves", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_limited_label_curves.pdf", "main_results.csv; baseline_results.csv", "Macro-F1; Fake-F1", DATASETS, methods, "Mean across dataset-seed test results; shaded band is one standard deviation.", "main", "Two-panel limited-label curve."))


def plot_ranking_curves(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    metrics = [("pr_auc", "PR-AUC (%)"), ("top10_fake_capture", "Top-10% fake capture (%)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    x = np.array([r * 100 for r in RATIOS])
    for ax, (metric, ylabel), panel in zip(axes, metrics, ["a", "b"]):
        for method in methods:
            data = combined[combined["method"] == method]
            summary = data.groupby("known_fake_ratio")[metric].agg(["mean", "std"]).reindex(RATIOS)
            if summary["mean"].isna().all():
                continue
            mean = pct(summary["mean"])
            std = pct(summary["std"].fillna(0))
            color = METHOD_COLORS.get(method, COLORS["gray"])
            ax.plot(x, mean, marker="D" if method == "LLM-PDPL" else "o", linewidth=2.0 if method == "LLM-PDPL" else 1.4, markersize=4.2, color=color, label=method_label(method))
            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
        ax.set_xlabel("Known fake labels (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        subtle_grid(ax, "y")
        add_panel_label(ax, panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=min(4, len(labels)), loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_fig(fig, "fig_sci_limited_label_ranking", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_limited_label_ranking.pdf", "main_results.csv; baseline_results.csv", "PR-AUC; Top-10% Fake Capture", DATASETS, methods, "Mean across dataset-seed test results; shaded band is one standard deviation.", "main/appendix", "Shows that ranking metrics can favor RoBERTa-base."))


def plot_ablation_impact(ablation: pd.DataFrame, project_fig: Path, overleaf_fig: Path, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    data = ablation[ablation["known_fake_ratio"].round(2) == RATIO_MAIN]
    variants = [v for v in VARIANT_NAMES if v in data["variant"].unique()]
    summary = data.groupby("variant")[["macro_f1", "fake_f1"]].mean().reindex(variants)
    full_macro = float(summary.loc["full", "macro_f1"])
    full_fake = float(summary.loc["full", "fake_f1"])
    variants_wo = [v for v in variants if v != "full"]
    drops_macro = [(full_macro - float(summary.loc[v, "macro_f1"])) * 100 for v in variants_wo]
    drops_fake = [(full_fake - float(summary.loc[v, "fake_f1"])) * 100 for v in variants_wo]
    y = np.arange(len(variants_wo))
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    height = 0.34
    ax.barh(y - height / 2, drops_macro, height=height, color=COLORS["blue"], alpha=0.9, label="Macro-F1 drop")
    ax.barh(y + height / 2, drops_fake, height=height, color=COLORS["orange"], alpha=0.9, label="Fake-F1 drop")
    ax.axvline(0, color="#222222", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([VARIANT_NAMES[v] for v in variants_wo])
    ax.invert_yaxis()
    ax.set_xlabel("Performance drop from full model (percentage points)")
    subtle_grid(ax, "x")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.56, 1.13), ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_fig(fig, "fig_sci_ablation_impact", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_ablation_impact.pdf", "ablation_results.csv", "Macro-F1 drop; Fake-F1 drop", DATASETS, variants_wo, "Mean across dataset-seed test results at 20% known fake labels; drops relative to full model.", "main", "Negative values would indicate an ablation outperforming the full model."))

    # Appendix per-dataset ablation impact.
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.2), sharex=True)
    axes_flat = axes.ravel()
    for ax, dataset in zip(axes_flat, DATASETS):
        ds = data[data["dataset"] == dataset]
        ds_summary = ds.groupby("variant")[["macro_f1", "fake_f1"]].mean().reindex(variants)
        if ds_summary.empty or "full" not in ds_summary.index:
            ax.axis("off")
            continue
        dm = [(float(ds_summary.loc["full", "macro_f1"]) - float(ds_summary.loc[v, "macro_f1"])) * 100 for v in variants_wo]
        df = [(float(ds_summary.loc["full", "fake_f1"]) - float(ds_summary.loc[v, "fake_f1"])) * 100 for v in variants_wo]
        ax.barh(y - height / 2, dm, height=height, color=COLORS["blue"], alpha=0.9)
        ax.barh(y + height / 2, df, height=height, color=COLORS["orange"], alpha=0.9)
        ax.axvline(0, color="#222222", linewidth=0.7)
        ax.set_yticks(y)
        ax.set_yticklabels([VARIANT_NAMES[v].replace("w/o ", "-") for v in variants_wo], fontsize=6.8)
        ax.invert_yaxis()
        ax.set_title(dataset_label(dataset))
        subtle_grid(ax, "x")
    axes_flat[-1].axis("off")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    # Manual legend handles because repeated subplots omit labels.
    axes_flat[-1].barh([], [], color=COLORS["blue"], label="Macro-F1")
    axes_flat[-1].barh([], [], color=COLORS["orange"], label="Fake-F1")
    fig.legend(*axes_flat[-1].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_appendix(fig, "app_sci_ablation_impact_by_dataset", appendix_dir, dpi)
    plt.close(fig)
    manifest.append(manifest_row("appendix/app_sci_ablation_impact_by_dataset.pdf", "ablation_results.csv", "Macro-F1 drop; Fake-F1 drop", DATASETS, variants_wo, "Per-dataset mean over seeds at 20% known fake labels.", "appendix", "Appendix per-dataset ablation impact."))


def plot_audit_curves(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    panels = [
        (["top5_fake_capture", "top10_fake_capture", "top20_fake_capture"], "Fake capture rate (%)"),
        (["audit_precision_5", "audit_precision_10", "audit_precision_20"], "Audit precision (%)"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), sharex=True)
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    for ax, (metrics, ylabel), panel in zip(axes, panels, ["a", "b"]):
        for method in methods:
            if method not in data["method"].unique():
                continue
            means = data[data["method"] == method][metrics].mean()
            color = METHOD_COLORS.get(method, COLORS["gray"])
            ax.plot(AUDIT_BUDGETS, pct(means.values), marker="D" if method == "LLM-PDPL" else "o", linewidth=2.0 if method == "LLM-PDPL" else 1.4, markersize=4.2, color=color, label=method_label(method))
        if "capture" in metrics[0]:
            ax.plot(AUDIT_BUDGETS, AUDIT_BUDGETS, color="#777777", linestyle="--", linewidth=1.2, label="Random audit")
        ax.set_xlabel("Audit budget (% of reviews)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(AUDIT_BUDGETS)
        subtle_grid(ax, "y")
        add_panel_label(ax, panel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_fig(fig, "fig_sci_audit_curves", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_audit_curves.pdf", "main_results.csv; baseline_results.csv", "Top-K Fake Capture; Audit Precision@K", DATASETS, methods, "Mean across dataset-seed test results at 20% known fake labels.", "main", "Only 5%, 10%, and 20% budgets are available; random audit is an analytical reference line for capture."))


def plot_preservation_tradeoff(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    summary = data.groupby("method")[["fake_f1", "real_preservation_rate", "expected_utility"]].mean().reindex(methods)
    utilities = summary["expected_utility"].values
    util_min, util_max = np.nanmin(utilities), np.nanmax(utilities)
    sizes = 48 + 150 * (utilities - util_min) / (util_max - util_min + 1e-9)
    fig, ax = plt.subplots(figsize=(5.9, 3.6))
    key_labels = {"LLM-PDPL", "plm_roberta-base"}
    for i, (method, row) in enumerate(summary.iterrows()):
        if row.isna().any():
            continue
        ax.scatter(
            row["fake_f1"] * 100,
            row["real_preservation_rate"] * 100,
            s=sizes[i],
            color=METHOD_COLORS.get(method, COLORS["gray"]),
            alpha=0.88,
            edgecolor="white",
            linewidth=0.8,
            label=method_label(method),
        )
        if method in key_labels:
            ax.annotate(method_label(method), (row["fake_f1"] * 100, row["real_preservation_rate"] * 100), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Fake-F1 (%)")
    ax.set_ylabel("Real Review Preservation Rate (%)")
    subtle_grid(ax, "both")
    ax.text(0.02, 0.02, "Marker size: expected utility", transform=ax.transAxes, fontsize=7.3, color="#555555")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout(rect=(0, 0, 0.78, 1))
    save_fig(fig, "fig_sci_preservation_tradeoff", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_preservation_tradeoff.pdf", "main_results.csv; baseline_results.csv", "Fake-F1; Real Review Preservation Rate; Expected Utility", DATASETS, methods, "Mean across dataset-seed test results at 20% known fake labels.", "main", "Marker size encodes expected moderation utility."))


def plot_utility_workload(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    summary = data.groupby("method")[["expected_utility", "workload_reduction"]].agg(["mean", "std"]).reindex(methods)
    labels = [method_label(m) for m in methods]
    y = np.arange(len(methods))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
    axes[0].barh(y, summary[("expected_utility", "mean")], xerr=summary[("expected_utility", "std")].fillna(0), color=COLORS["blue"], alpha=0.9, capsize=2)
    axes[0].set_xlabel("Expected moderation utility")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    subtle_grid(axes[0], "x")
    add_panel_label(axes[0], "a")
    axes[1].barh(y, pct(summary[("workload_reduction", "mean")]), xerr=pct(summary[("workload_reduction", "std")].fillna(0)), color=COLORS["orange"], alpha=0.9, capsize=2)
    axes[1].set_xlabel("Workload reduction (%)")
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    subtle_grid(axes[1], "x")
    add_panel_label(axes[1], "b")
    fig.tight_layout()
    save_fig(fig, "fig_sci_moderation_utility", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_moderation_utility.pdf", "main_results.csv; baseline_results.csv", "Expected Moderation Utility; Workload Reduction", DATASETS, methods, "Mean and standard deviation across dataset-seed test results at 20% known fake labels.", "main", "Two-panel operational value figure."))


def prediction_files(project_dir: Path, method: str, ratio: float) -> list[Path]:
    if method == "LLM-PDPL":
        files = (project_dir / "outputs" / "main").glob("*/ratio_*_seed_*/test_predictions.csv")
    else:
        files = (project_dir / "outputs" / "baselines").glob(f"*/ratio_*_seed_*/{method}_predictions.csv")
    selected: list[Path] = []
    for path in files:
        path_str = str(path).lower()
        if "smoke" in path_str or "audit" in path_str:
            continue
        match = re.search(r"ratio_(\d+\.\d+)_seed_", str(path))
        if match and round(float(match.group(1)), 2) == round(ratio, 2):
            selected.append(path)
    return sorted(selected)


def load_predictions(project_dir: Path, method: str, ratio: float, dataset: str | None = None) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in prediction_files(project_dir, method, ratio):
        parts = path.parts
        if "main" in parts:
            ds = parts[parts.index("main") + 1]
        elif "baselines" in parts:
            ds = parts[parts.index("baselines") + 1]
        else:
            ds = ""
        if dataset and ds != dataset:
            continue
        df = pd.read_csv(path)
        if {"y_true", "y_pred", "y_score"}.issubset(df.columns):
            df = df[["y_true", "y_pred", "y_score"]].copy()
            df["dataset"] = ds
            df["method"] = method
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_risk_distribution(project_dir: Path, project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    methods = ["LLM-PDPL", "plm_roberta-base"]
    frames = [load_predictions(project_dir, method, RATIO_MAIN) for method in methods]
    if any(df.empty for df in frames):
        manifest.append(manifest_row("fig_sci_risk_score_distribution.pdf", "outputs/main; outputs/baselines", "y_score", DATASETS, methods, "Skipped", "appendix", "Skipped because prediction-level files were unavailable."))
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    bins = np.linspace(0, 1, 36)
    for ax, method, df, panel in zip(axes, methods, frames, ["a", "b"]):
        real = df[df["y_true"] == 0]["y_score"].astype(float).values
        fake = df[df["y_true"] == 1]["y_score"].astype(float).values
        ax.hist(real, bins=bins, density=True, histtype="stepfilled", alpha=0.38, color=COLORS["sky"], label="Genuine")
        ax.hist(fake, bins=bins, density=True, histtype="stepfilled", alpha=0.38, color=COLORS["vermillion"], label="Fake")
        ax.hist(real, bins=bins, density=True, histtype="step", color=COLORS["sky"], linewidth=1.1)
        ax.hist(fake, bins=bins, density=True, histtype="step", color=COLORS["vermillion"], linewidth=1.1)
        ax.set_title(method_label(method))
        ax.set_xlabel("Fake-risk score")
        ax.set_xlim(0, 1)
        subtle_grid(ax, "y")
        add_panel_label(ax, panel)
    axes[0].set_ylabel("Density")
    axes[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2)
    fig.tight_layout()
    save_fig(fig, "fig_sci_risk_score_distribution", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_risk_score_distribution.pdf", "outputs/main/*/test_predictions.csv; outputs/baselines/*/plm_roberta-base_predictions.csv", "y_true; y_score", DATASETS, methods, "Pooled full-run test predictions at 20% known fake labels.", "appendix", "Risk-score separation from prediction-level files."))


def plot_heatmap(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    data = combined[(combined["known_fake_ratio"].round(2) == RATIO_MAIN) & (combined["method"].isin(methods))]
    pivot = data.groupby(["dataset", "method"])["macro_f1"].mean().unstack("method").reindex(index=DATASETS, columns=methods)
    values = pivot.values * 100
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    im = ax.imshow(values, cmap="Blues", aspect="auto", vmin=max(0, np.nanmin(values) - 4), vmax=min(100, np.nanmax(values) + 4))
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels([method_label(m) for m in methods], rotation=35, ha="right")
    ax.set_yticks(np.arange(len(DATASETS)))
    ax.set_yticklabels([dataset_label(d) for d in DATASETS])
    for i in range(len(DATASETS)):
        for j in range(len(methods)):
            val = values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7, color="#111111")
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label("Macro-F1 (%)")
    fig.tight_layout()
    save_fig(fig, "fig_sci_dataset_method_heatmap", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_dataset_method_heatmap.pdf", "main_results.csv; baseline_results.csv", "Macro-F1", DATASETS, methods, "Mean over seeds at 20% known fake labels for each dataset-method cell.", "appendix/main optional", "Cross-dataset robustness heatmap."))


def dataset_method_macro_f1(combined: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    data = combined[
        (combined["known_fake_ratio"].round(2) == RATIO_MAIN)
        & (combined["method"].isin(methods))
        & (combined["dataset"].isin(DATASETS))
    ]
    summary = (
        data.groupby(["dataset", "method"], as_index=False)["macro_f1"]
        .mean()
        .assign(macro_f1_pct=lambda df: df["macro_f1"] * 100.0)
    )
    available = summary.groupby("method")["dataset"].nunique()
    complete_methods = [m for m in methods if int(available.get(m, 0)) == len(DATASETS)]
    return summary[summary["method"].isin(complete_methods)].copy()


def plot_dataset_method_candidates(combined: pd.DataFrame, methods: list[str], project_fig: Path, overleaf_fig: Path, dpi: int, manifest: list[dict]) -> None:
    summary = dataset_method_macro_f1(combined, methods)
    if summary.empty:
        manifest.append(manifest_row("fig_sci_dataset_method_dotplot.pdf", "main_results.csv; baseline_results.csv", "Macro-F1", DATASETS, methods, "Skipped", "main/appendix", "Skipped because no complete dataset-method rows were available."))
        return

    complete_methods = [m for m in methods if m in summary["method"].unique()]
    global_order = (
        summary.groupby("method")["macro_f1_pct"]
        .mean()
        .reindex(complete_methods)
        .sort_values(ascending=True)
        .index
        .tolist()
    )
    x_min = max(0.0, math.floor((summary["macro_f1_pct"].min() - 5.0) / 5.0) * 5.0)
    x_max = min(100.0, math.ceil((summary["macro_f1_pct"].max() + 3.0) / 5.0) * 5.0)

    # Candidate A: small-multiple Cleveland dot plot.
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(9.2, 3.85), sharex=True, sharey=True)
    y = np.arange(len(global_order))
    for ax, dataset in zip(axes, DATASETS):
        ds = summary[summary["dataset"] == dataset].set_index("method")
        baseline_values = [float(ds.loc[m, "macro_f1_pct"]) for m in global_order if m != "LLM-PDPL" and m in ds.index]
        if baseline_values:
            ax.axvline(max(baseline_values), color="#9A9A9A", linestyle=(0, (2, 2)), linewidth=0.9, zorder=0)
        for j, method in enumerate(global_order):
            if method not in ds.index:
                continue
            value = float(ds.loc[method, "macro_f1_pct"])
            is_ours = method == "LLM-PDPL"
            ax.plot([x_min, value], [j, j], color="#E3E3E3", linewidth=1.0, zorder=1)
            ax.scatter(
                value,
                j,
                s=46 if is_ours else 28,
                marker="D" if is_ours else "o",
                color=METHOD_COLORS.get(method, COLORS["gray"]) if is_ours else "#6F6F6F",
                edgecolor="#111111" if is_ours else "white",
                linewidth=0.7,
                zorder=3,
            )
        ax.set_title(dataset_label(dataset), pad=8)
        ax.set_xlim(x_min, x_max)
        ax.set_xlabel("Macro-F1 (%)")
        subtle_grid(ax, "x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([method_label(m) for m in global_order])
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    handles = [
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=METHOD_COLORS["LLM-PDPL"], markeredgecolor="#111111", markersize=5.8, label="LLM-PDPL"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#6F6F6F", markeredgecolor="white", markersize=5.3, label="Baseline"),
        plt.Line2D([0], [0], color="#9A9A9A", linestyle=(0, (2, 2)), linewidth=0.9, label="Best baseline"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", bbox_to_anchor=(0.53, 1.05), ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8)
    save_fig(fig, "fig_sci_dataset_method_dotplot", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_dataset_method_dotplot.pdf", "main_results.csv; baseline_results.csv", "Macro-F1", DATASETS, complete_methods, "Mean over seeds at 20% known fake labels for each dataset-method cell.", "main/appendix", "Replacement small-multiple Cleveland dot plot for dataset-level Macro-F1; dotted line marks the best baseline in each dataset."))

    # Candidate B: dataset-wise grouped lollipop plot.
    ordered_rows: list[tuple[str, str, float]] = []
    for dataset in DATASETS:
        ds = summary[summary["dataset"] == dataset].set_index("method")
        for method in global_order[::-1]:
            if method in ds.index:
                ordered_rows.append((dataset, method, float(ds.loc[method, "macro_f1_pct"])))
    n_rows = len(ordered_rows)
    y_pos = np.arange(n_rows)
    fig, ax = plt.subplots(figsize=(7.8, 7.2))
    for i, (dataset, method, value) in enumerate(ordered_rows):
        is_ours = method == "LLM-PDPL"
        ax.hlines(i, x_min, value, color="#D8D8D8", linewidth=1.05)
        ax.scatter(
            value,
            i,
            s=48 if is_ours else 26,
            marker="D" if is_ours else "o",
            color=METHOD_COLORS.get(method, COLORS["gray"]) if is_ours else "#777777",
            edgecolor="#111111" if is_ours else "white",
            linewidth=0.7,
            zorder=3,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels([method_label(method) for _, method, _ in ordered_rows], fontsize=7.2)
    group_centers = []
    for idx, dataset in enumerate(DATASETS):
        start = idx * len(global_order)
        end = start + len(global_order) - 1
        group_centers.append((start + end) / 2)
        if idx > 0:
            ax.axhline(start - 0.5, color="#BBBBBB", linewidth=0.55)
    label_x = x_min - (x_max - x_min) * 0.33
    for center, dataset in zip(group_centers, DATASETS):
        ax.text(label_x, center, dataset_label(dataset), ha="right", va="center", fontsize=8.5, fontweight="bold", clip_on=False)
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("Macro-F1 (%)")
    ax.invert_yaxis()
    subtle_grid(ax, "x")
    fig.tight_layout(rect=(0.30, 0, 1, 1))
    save_fig(fig, "fig_sci_dataset_method_lollipop", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_dataset_method_lollipop.pdf", "main_results.csv; baseline_results.csv", "Macro-F1", DATASETS, complete_methods, "Mean over seeds at 20% known fake labels for each dataset-method cell.", "appendix", "Dataset-wise grouped lollipop alternative to the heatmap."))

    # Candidate C: performance gap relative to LLM-PDPL.
    gap_methods = [m for m in complete_methods if m != "LLM-PDPL"]
    fig, ax = plt.subplots(figsize=(6.9, 3.8))
    y = np.arange(len(DATASETS))
    offsets = np.linspace(-0.24, 0.24, max(len(gap_methods), 1))
    for offset, method in zip(offsets, gap_methods):
        gaps = []
        for dataset in DATASETS:
            ds = summary[summary["dataset"] == dataset].set_index("method")
            gaps.append(float(ds.loc["LLM-PDPL", "macro_f1_pct"] - ds.loc[method, "macro_f1_pct"]))
        ax.plot(gaps, y + offset, marker="o", linewidth=1.15, markersize=4.0, color=METHOD_COLORS.get(method, COLORS["gray"]), label=method_label(method))
    ax.axvline(0, color="#222222", linewidth=0.85)
    ax.set_yticks(y)
    ax.set_yticklabels([dataset_label(d) for d in DATASETS])
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 gap: LLM-PDPL minus baseline (percentage points)")
    subtle_grid(ax, "x")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    fig.tight_layout(rect=(0, 0, 0.78, 1))
    save_fig(fig, "fig_sci_dataset_performance_gap", project_fig, overleaf_fig, dpi)
    plt.close(fig)
    manifest.append(manifest_row("fig_sci_dataset_performance_gap.pdf", "main_results.csv; baseline_results.csv", "Macro-F1 gap", DATASETS, gap_methods, "Mean over seeds at 20% known fake labels; positive values mean LLM-PDPL is higher.", "appendix", "Dataset-wise Macro-F1 difference between LLM-PDPL and each baseline."))


def plot_appendix_limited(combined: pd.DataFrame, methods: list[str], metric: str, ylabel: str, stem: str, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.1), sharex=True)
    axes_flat = axes.ravel()
    x = np.array([r * 100 for r in RATIOS])
    for ax, dataset in zip(axes_flat, DATASETS):
        ds = combined[combined["dataset"] == dataset]
        for method in methods:
            data = ds[ds["method"] == method]
            if data.empty or metric not in data.columns:
                continue
            summary = data.groupby("known_fake_ratio")[metric].agg(["mean", "std"]).reindex(RATIOS)
            color = METHOD_COLORS.get(method, COLORS["gray"])
            ax.plot(x, pct(summary["mean"]), marker="D" if method == "LLM-PDPL" else "o", linewidth=1.5, markersize=3.5, color=color, label=method_label(method))
            ax.fill_between(x, pct(summary["mean"] - summary["std"].fillna(0)), pct(summary["mean"] + summary["std"].fillna(0)), color=color, alpha=0.10, linewidth=0)
        ax.set_title(dataset_label(dataset))
        ax.set_xticks(x)
        subtle_grid(ax, "y")
    axes_flat[-1].axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in axes[-1, :2]:
        ax.set_xlabel("Known fake labels (%)")
    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=min(4, len(labels)), bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_appendix(fig, stem, appendix_dir, dpi)
    plt.close(fig)
    manifest.append(manifest_row(f"appendix/{stem}.pdf", "main_results.csv; baseline_results.csv", metric, DATASETS, methods, "Per-dataset mean over seeds with shaded one-standard-deviation bands.", "appendix", f"Per-dataset {ylabel} limited-label curves."))


def confusion_matrix_counts(df: pd.DataFrame) -> np.ndarray:
    y_true = df["y_true"].astype(int).values
    y_pred = df["y_pred"].astype(int).values
    return np.array(
        [
            [np.sum((y_true == 0) & (y_pred == 0)), np.sum((y_true == 0) & (y_pred == 1))],
            [np.sum((y_true == 1) & (y_pred == 0)), np.sum((y_true == 1) & (y_pred == 1))],
        ],
        dtype=int,
    )


def plot_confusion_matrices(project_dir: Path, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    methods = ["LLM-PDPL", "plm_roberta-base"]
    fig, axes = plt.subplots(len(methods), len(DATASETS), figsize=(10.4, 4.2))
    for r, method in enumerate(methods):
        for c, dataset in enumerate(DATASETS):
            ax = axes[r, c]
            df = load_predictions(project_dir, method, RATIO_MAIN, dataset)
            if df.empty:
                ax.axis("off")
                continue
            cm = confusion_matrix_counts(df)
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=7)
            if r == 0:
                ax.set_title(dataset_label(dataset), fontsize=8.5)
            if c == 0:
                ax.set_ylabel(method_label(method))
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["Pred real", "Pred fake"], rotation=30, ha="right", fontsize=6.5)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["Real", "Fake"], fontsize=6.5)
    fig.tight_layout()
    save_appendix(fig, "app_sci_confusion_matrices", appendix_dir, dpi)
    plt.close(fig)
    manifest.append(manifest_row("appendix/app_sci_confusion_matrices.pdf", "outputs/main; outputs/baselines", "y_true; y_pred", DATASETS, methods, "Pooled full-run test predictions across seeds at 20% known fake labels.", "appendix", "Confusion matrices for LLM-PDPL and RoBERTa-base."))


def roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y = y_true[order]
    pos = np.sum(y == 1)
    neg = np.sum(y == 0)
    if pos == 0 or neg == 0:
        return np.array([]), np.array([])
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    return np.r_[0, fp / neg, 1], np.r_[0, tp / pos, 1]


def pr_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y = y_true[order]
    pos = np.sum(y == 1)
    if pos == 0:
        return np.array([]), np.array([])
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / pos
    return np.r_[0, recall], np.r_[1, precision]


def plot_roc_pr(project_dir: Path, appendix_dir: Path, dpi: int, manifest: list[dict]) -> None:
    methods = ["LLM-PDPL", "plm_roberta-base"]
    for kind in ["roc", "pr"]:
        fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.0))
        axes_flat = axes.ravel()
        for ax, dataset in zip(axes_flat, DATASETS):
            for method in methods:
                df = load_predictions(project_dir, method, RATIO_MAIN, dataset)
                if df.empty:
                    continue
                y_true = df["y_true"].astype(int).values
                y_score = df["y_score"].astype(float).values
                if kind == "roc":
                    x, y = roc_curve_np(y_true, y_score)
                    xlabel, ylabel = "False positive rate", "True positive rate"
                else:
                    x, y = pr_curve_np(y_true, y_score)
                    xlabel, ylabel = "Recall", "Precision"
                if len(x) == 0:
                    continue
                ax.plot(x, y, linewidth=1.4, color=METHOD_COLORS.get(method, COLORS["gray"]), label=method_label(method))
            ax.set_title(dataset_label(dataset))
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            subtle_grid(ax, "both")
        axes_flat[-1].axis("off")
        handles, labels = axes_flat[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        stem = "app_sci_roc_curves" if kind == "roc" else "app_sci_pr_curves"
        save_appendix(fig, stem, appendix_dir, dpi)
        plt.close(fig)
        manifest.append(manifest_row(f"appendix/{stem}.pdf", "outputs/main; outputs/baselines", kind.upper(), DATASETS, methods, "Pooled full-run test predictions across seeds at 20% known fake labels.", "appendix", f"{kind.upper()} curves for LLM-PDPL and RoBERTa-base."))


def write_manifest(path: Path, rows: list[dict]) -> None:
    columns = ["figure_file", "source_file", "metric", "datasets", "methods", "aggregation", "inserted_recommended", "notes"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def latex_block(stem: str, caption: str, label: str, width: str = "0.92\\textwidth") -> str:
    return (
        "\\begin{figure}[t]\n"
        "    \\centering\n"
        f"    \\includegraphics[width={width}]{{figs/{stem}.pdf}}\n"
        f"    \\caption{{{caption}}}\n"
        f"    \\label{{{label}}}\n"
        "\\end{figure}"
    )


def write_report(overleaf_dir: Path, manifest: list[dict], skipped: list[str]) -> None:
    main_recs = [row for row in manifest if row["inserted_recommended"] == "main"]
    appendix_recs = [row for row in manifest if row["inserted_recommended"] == "appendix"]
    optional_recs = [row for row in manifest if "optional" in row["inserted_recommended"]]
    blocks = [
        latex_block("fig_sci_overall_performance_dotplot", "Multi-metric comparison under the 20\\% known-fake-label setting.", "fig:sci_overall_performance_dotplot", "\\textwidth"),
        latex_block("fig_sci_limited_label_curves", "Limited-label learning curves for Macro-F1 and Fake-F1.", "fig:sci_limited_label_curves", "\\textwidth"),
        latex_block("fig_sci_ablation_impact", "Ablation impact measured as performance drop relative to the full model.", "fig:sci_ablation_impact", "0.92\\textwidth"),
        latex_block("fig_sci_audit_curves", "Audit-oriented fake capture and precision curves under limited audit budgets.", "fig:sci_audit_curves", "\\textwidth"),
        latex_block("fig_sci_preservation_tradeoff", "Trade-off between fake-review detection and real-review preservation.", "fig:sci_preservation_tradeoff", "0.82\\textwidth"),
        latex_block("fig_sci_moderation_utility", "Expected moderation utility and workload reduction for selected methods.", "fig:sci_moderation_utility", "\\textwidth"),
        latex_block("fig_sci_dataset_method_dotplot", "Dataset-level Macro-F1 of representative methods under the 20\\% known-fake-label setting. Each panel reports one dataset, allowing method rankings and cross-dataset variation to be compared without relying on color intensity.", "fig:dataset_method_dotplot", "\\textwidth"),
    ]
    lines: list[str] = []
    lines.append("# SCI Result Figure Report\n")
    lines.append("Generated from completed full server results only. Smoke-test results were not used.\n")
    lines.append("## Generated Figures\n")
    for row in manifest:
        lines.append(f"- `{row['figure_file']}`: {row['metric']} from `{row['source_file']}`")
    lines.append("\n## Recommended for Main Text\n")
    for row in main_recs:
        lines.append(f"- `{row['figure_file']}`: {row['notes']}")
    lines.append("\n## Recommended for Appendix / Supplement\n")
    for row in appendix_recs + optional_recs:
        lines.append(f"- `{row['figure_file']}`: {row['notes']}")
    lines.append("\n## Skipped Figures\n")
    if skipped:
        for item in skipped:
            lines.append(f"- {item}")
    else:
        lines.append("- None of the requested SCI-style figures were skipped. Sensitivity plots for gamma/delta/beta/loss weights were not generated because no hyperparameter-sweep result file was available.")
    lines.append("\n## Interpretation Warnings\n")
    lines.append("- LLM-PDPL leads on Macro-F1 and Fake-F1, but RoBERTa-base remains stronger on several ranking-oriented metrics such as PR-AUC and top-audit capture.")
    lines.append("- Error bands and bars reflect variation over dataset-seed result rows, so they mix cross-dataset heterogeneity with seed variation.")
    lines.append("- Risk-score, ROC, PR, and confusion-matrix figures use full prediction CSVs for LLM-PDPL and RoBERTa-base at the 20% known-fake-label setting.")
    lines.append("\n## Replacement of Dataset-Method Heatmap\n")
    lines.append("- The original dataset-method heatmap was replaced because color intensity and embedded cell values made method rankings harder to read in print.")
    lines.append("- Generated candidates: `fig_sci_dataset_method_dotplot.pdf`, `fig_sci_dataset_method_lollipop.pdf`, and `fig_sci_dataset_performance_gap.pdf`.")
    lines.append("- Recommended manuscript replacement: `fig_sci_dataset_method_dotplot.pdf`, a small-multiple Cleveland dot plot.")
    lines.append("- Source data: completed full server results from `main_results.csv` and `baseline_results.csv`, restricted to the 20% known-fake-label setting.")
    lines.append("- Methods are included only when valid rows exist for all five datasets; no missing method was imputed.")
    lines.append("- The lollipop and gap plots are retained as alternatives or appendix candidates.")
    lines.append("\n## Suggested LaTeX Blocks\n")
    lines.append("```latex")
    lines.extend(blocks)
    lines.append("```")
    lines.append("\n## Quality Check\n")
    lines.append("- PDF and 300-dpi PNG versions were generated.")
    lines.append("- Method and dataset names were normalized.")
    lines.append("- Figures were saved under `D:/overleaf/overleaf-dss/figs` and copied under `D:/jupter_notebook/PDPL-FRD/figures/sci_result_figures`.")
    lines.append("- The manuscript figure block can be updated to reference `fig_sci_dataset_method_dotplot.pdf`; in the current replacement task this update was applied separately from figure generation.")
    (overleaf_dir / "sci_result_figure_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    project_dir = args.project_dir
    overleaf_dir = args.overleaf_dir
    project_fig = project_dir / "figures" / "sci_result_figures"
    overleaf_fig = overleaf_dir / "figs"
    appendix_dir = overleaf_fig / "appendix"
    ensure_dirs(project_fig, overleaf_fig, appendix_dir)
    set_style()
    combined, ablation, limited, main_df = read_all(project_dir)
    selections = selected_methods(combined)
    manifest: list[dict] = []
    skipped: list[str] = []

    overall_methods = selections["overall"]  # type: ignore[assignment]
    curve_methods = selections["curves"]  # type: ignore[assignment]
    utility_methods = selections["utility"]  # type: ignore[assignment]
    heatmap_methods = selections["heatmap"]  # type: ignore[assignment]

    plot_overall_dotplot(combined, overall_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_limited_curves(combined, curve_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_ranking_curves(combined, curve_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_ablation_impact(ablation, project_fig, overleaf_fig, appendix_dir, args.png_dpi, manifest)
    plot_audit_curves(combined, utility_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_preservation_tradeoff(combined, overall_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_utility_workload(combined, utility_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_risk_distribution(project_dir, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_heatmap(combined, heatmap_methods, project_fig, overleaf_fig, args.png_dpi, manifest)
    plot_dataset_method_candidates(combined, heatmap_methods, project_fig, overleaf_fig, args.png_dpi, manifest)

    plot_appendix_limited(combined, curve_methods, "macro_f1", "Macro-F1 (%)", "app_sci_limited_macro_f1_by_dataset", appendix_dir, args.png_dpi, manifest)
    plot_appendix_limited(combined, curve_methods, "fake_f1", "Fake-F1 (%)", "app_sci_limited_fake_f1_by_dataset", appendix_dir, args.png_dpi, manifest)
    plot_appendix_limited(combined, curve_methods, "pr_auc", "PR-AUC (%)", "app_sci_limited_prauc_by_dataset", appendix_dir, args.png_dpi, manifest)
    plot_confusion_matrices(project_dir, appendix_dir, args.png_dpi, manifest)
    plot_roc_pr(project_dir, appendix_dir, args.png_dpi, manifest)
    skipped.append("Sensitivity plots for gamma, delta, beta, and loss weights: no hyperparameter-sweep result file was found.")

    manifest_path = project_dir / "results" / "sci_result_figures_manifest.csv"
    write_manifest(manifest_path, manifest)
    project_appendix = project_fig / "appendix"
    ensure_dirs(project_appendix)
    for path in appendix_dir.glob("app_sci_*.*"):
        if path.suffix.lower() in {".pdf", ".png"}:
            shutil.copy2(path, project_appendix / path.name)
    write_report(overleaf_dir, manifest, skipped)
    print(f"Generated {len(manifest)} SCI-style figure entries.")
    print(f"Manifest: {manifest_path}")
    print(f"Report: {overleaf_dir / 'sci_result_figure_report.md'}")


if __name__ == "__main__":
    main()
