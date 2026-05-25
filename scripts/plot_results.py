import argparse
import glob
import os
from pathlib import Path

import pandas as pd


def _load(path):
    return pd.read_csv(path) if path and os.path.exists(path) and os.path.getsize(path) > 0 else pd.DataFrame()


def _save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    fig.savefig(out_dir / f"{name}.pdf")


def line_plot(df, metric, ylabel, name, out_dir):
    if df.empty or metric not in df.columns:
        return
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for method, g in df.groupby("method"):
        curve = g.groupby("known_fake_ratio", as_index=False)[metric].mean().sort_values("known_fake_ratio")
        ax.plot(curve["known_fake_ratio"], curve[metric], marker="o", linewidth=2, label=method)
    ax.set_xlabel("Known fake label ratio")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, out_dir, name)
    plt.close(fig)


def ablation_plot(df, out_dir):
    if df.empty or "macro_f1" not in df.columns:
        return
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    curve = df.groupby("variant", as_index=False)["macro_f1"].mean().sort_values("macro_f1", ascending=False)
    ax.bar(curve["variant"], curve["macro_f1"], color="#4C78A8")
    ax.set_ylabel("Macro-F1")
    ax.set_xlabel("Ablation variant")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    _save(fig, out_dir, "ablation_macro_f1")
    plt.close(fig)


def workload_plot(df, out_dir):
    if df.empty or "workload_reduction" not in df.columns:
        return
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    curve = df.groupby("method", as_index=False)["workload_reduction"].mean().sort_values("workload_reduction", ascending=False)
    ax.bar(curve["method"], curve["workload_reduction"], color="#59A14F")
    ax.set_ylabel("Workload reduction")
    ax.set_xlabel("Method")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    _save(fig, out_dir, "workload_reduction_comparison")
    plt.close(fig)


def score_distribution(prediction_glob, out_dir):
    files = glob.glob(prediction_glob, recursive=True)
    if not files:
        return
    import matplotlib.pyplot as plt

    frames = []
    for path in files:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if {"y_true", "y_score"}.issubset(df.columns):
            frames.append(df[["y_true", "y_score"]])
    if not frames:
        return
    df = pd.concat(frames, ignore_index=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.hist(df.loc[df["y_true"] == 0, "y_score"], bins=30, alpha=0.65, label="Real", density=True, color="#4C78A8")
    ax.hist(df.loc[df["y_true"] == 1, "y_score"], bins=30, alpha=0.65, label="Fake", density=True, color="#E15759")
    ax.set_xlabel("Fake-risk score")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    ax.grid(True, linestyle="--", alpha=0.35)
    _save(fig, out_dir, "fake_risk_score_distribution")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate publication-style experiment plots.")
    parser.add_argument("--main_results", default="results/main_results.csv")
    parser.add_argument("--baseline_results", default="results/baseline_results.csv")
    parser.add_argument("--ablation_results", default="results/ablation_results.csv")
    parser.add_argument("--limited_label_curve", default="results/limited_label_curve.csv")
    parser.add_argument("--prediction_glob", default="outputs/**/*predictions.csv")
    parser.add_argument("--figures_dir", default="figures")
    args = parser.parse_args()

    out_dir = Path(args.figures_dir)
    main_df = _load(args.main_results)
    base_df = _load(args.baseline_results)
    limited_df = _load(args.limited_label_curve)
    if limited_df.empty:
        keep = ["dataset", "method", "known_fake_ratio", "seed", "macro_f1", "fake_f1", "pr_auc", "top10_fake_capture", "real_preservation_rate"]
        frames = [df[[c for c in keep if c in df.columns]] for df in [main_df, base_df] if not df.empty]
        limited_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        limited_df = pd.concat([limited_df, main_df[[c for c in limited_df.columns if c in main_df.columns]]] if not main_df.empty else [limited_df], ignore_index=True)

    line_plot(limited_df, "macro_f1", "Macro-F1", "macro_f1_limited_label", out_dir)
    line_plot(limited_df, "fake_f1", "Fake-F1", "fake_f1_limited_label", out_dir)
    line_plot(limited_df, "pr_auc", "PR-AUC", "pr_auc_limited_label", out_dir)
    line_plot(limited_df, "top10_fake_capture", "Top-10% fake capture rate", "top10_capture_limited_label", out_dir)
    line_plot(limited_df, "real_preservation_rate", "Real review preservation rate", "real_preservation_limited_label", out_dir)
    ablation_plot(_load(args.ablation_results), out_dir)
    workload_frames = [df for df in [main_df, base_df] if not df.empty]
    workload_plot(pd.concat(workload_frames, ignore_index=True) if workload_frames else pd.DataFrame(), out_dir)
    score_distribution(args.prediction_glob, out_dir)


if __name__ == "__main__":
    main()
