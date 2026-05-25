"""Create figure inventory and manuscript-agent handoff docs.

This script scans existing figure files only. It does not regenerate figures
and does not edit the manuscript.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import pandas as pd


PROJECT = Path(r"D:\jupter_notebook\PDPL-FRD")
OVERLEAF = Path(r"D:\overleaf\overleaf-dss")
RESULTS_DIR = PROJECT / "results"
FIG_DIRS = [
    OVERLEAF / "figs",
    OVERLEAF / "figs" / "appendix",
    PROJECT / "figures" / "sci_result_figures",
    PROJECT / "figures" / "sci_result_figures" / "appendix",
]

DATASETS = "Amazon CG/OR; BFRD; ViSpamReviews; Ott Corpus; DIFrauD-Product"
METHODS_MAIN = "LLM-PDPL; RoBERTa-base; TF-IDF+LR; TextCNN; BiLSTM; Pseudo-labeling; Self-training"
METHODS_CORE = "LLM-PDPL; RoBERTa-base; BERT-base; TF-IDF+LR; TextCNN; BiLSTM; Self-training"
METHODS_CURVES = "LLM-PDPL; RoBERTa-base; TF-IDF+LR; Self-training"
METHODS_LLM_ROBERTA = "LLM-PDPL; RoBERTa-base"


CAPTIONS = {
    "fig_sci_overall_performance_dotplot": "Multi-metric comparison under the 20% known-fake-label setting.",
    "fig_sci_limited_label_curves": "Limited-label learning curves for Macro-F1 and Fake-F1.",
    "fig_sci_limited_label_ranking": "Limited-label learning curves for PR-AUC and Top-10% Fake Capture.",
    "fig_sci_ablation_impact": "Ablation impact measured as performance drop relative to the full model.",
    "fig_sci_audit_curves": "Audit-oriented fake capture and precision curves under limited audit budgets.",
    "fig_sci_preservation_tradeoff": "Trade-off between fake-review detection and real-review preservation.",
    "fig_sci_moderation_utility": "Expected moderation utility and workload reduction for selected methods.",
    "fig_sci_risk_score_distribution": "Risk-score distributions for genuine and fake reviews using prediction-level outputs.",
    "fig_sci_dataset_method_dotplot": "Dataset-level Macro-F1 of representative methods under the 20% known-fake-label setting.",
    "fig_sci_dataset_method_lollipop": "Dataset-wise grouped lollipop view of Macro-F1 under the 20% known-fake-label setting.",
    "fig_sci_dataset_performance_gap": "Dataset-wise Macro-F1 gap between LLM-PDPL and each baseline.",
    "fig_sci_dataset_method_heatmap": "Dataset-level Macro-F1 heatmap for selected methods under the 20% known-fake-label setting.",
    "appendix/app_sci_limited_macro_f1_by_dataset": "Per-dataset Macro-F1 limited-label curves.",
    "appendix/app_sci_limited_fake_f1_by_dataset": "Per-dataset Fake-F1 limited-label curves.",
    "appendix/app_sci_limited_prauc_by_dataset": "Per-dataset PR-AUC limited-label curves.",
    "appendix/app_sci_ablation_impact_by_dataset": "Per-dataset ablation impact under the 20% known-fake-label setting.",
    "appendix/app_sci_confusion_matrices": "Confusion matrices for LLM-PDPL and RoBERTa-base under the 20% known-fake-label setting.",
    "appendix/app_sci_roc_curves": "ROC curves for LLM-PDPL and RoBERTa-base under the 20% known-fake-label setting.",
    "appendix/app_sci_pr_curves": "Precision-recall curves for LLM-PDPL and RoBERTa-base under the 20% known-fake-label setting.",
}

SECTION_MAP = {
    "fig_sci_overall_performance_dotplot": "Section 6.1 Overall Fake Review Detection Performance",
    "fig_sci_limited_label_curves": "Section 6.2 Performance under Limited Labels",
    "fig_sci_limited_label_ranking": "Section 6.2 or Section 6.4; main if ranking claims are emphasized",
    "fig_sci_ablation_impact": "Section 6.3 Ablation Study",
    "fig_sci_audit_curves": "Section 6.4 Moderation-Oriented Evaluation",
    "fig_sci_preservation_tradeoff": "Section 6.4 or Appendix",
    "fig_sci_moderation_utility": "Section 6.4 Moderation-Oriented Evaluation",
    "fig_sci_dataset_method_dotplot": "Section 6.5 Robustness and Additional Analysis, or Appendix",
    "fig_sci_risk_score_distribution": "Appendix",
    "fig_sci_dataset_method_lollipop": "Appendix alternative",
    "fig_sci_dataset_performance_gap": "Appendix alternative / robustness discussion",
    "fig_sci_dataset_method_heatmap": "Not recommended; replaced by dot plot",
}

MAIN_RECOMMENDED = {
    "fig_sci_overall_performance_dotplot",
    "fig_sci_limited_label_curves",
    "fig_sci_limited_label_ranking",
    "fig_sci_ablation_impact",
    "fig_sci_audit_curves",
    "fig_sci_moderation_utility",
}

APPENDIX_RECOMMENDED = {
    "fig_sci_preservation_tradeoff",
    "fig_sci_dataset_method_dotplot",
    "fig_sci_risk_score_distribution",
    "fig_sci_dataset_performance_gap",
    "app_sci_limited_macro_f1_by_dataset",
    "app_sci_limited_fake_f1_by_dataset",
    "app_sci_limited_prauc_by_dataset",
    "app_sci_ablation_impact_by_dataset",
    "app_sci_confusion_matrices",
    "app_sci_roc_curves",
    "app_sci_pr_curves",
}

APPENDIX_ALTERNATIVE = {"fig_sci_dataset_method_lollipop"}
NOT_RECOMMENDED = {"fig_sci_dataset_method_heatmap", "fig_dataset_method_heatmap"}

MANUAL_META = {
    "ablation_results": ("ablation_results.csv", "Macro-F1 / Fake-F1 ablation summary", DATASETS, "LLM-PDPL ablation variants", "Legacy figure; superseded by fig_sci_ablation_impact."),
    "limited_label_curve": ("limited_label_curve.csv", "Limited-label curve", DATASETS, METHODS_CURVES, "Legacy figure; superseded by fig_sci_limited_label_curves."),
    "macro_f1_limited_label_server_full": ("main_results.csv; baseline_results.csv", "Macro-F1", DATASETS, METHODS_CURVES, "Server-full legacy single-metric curve; superseded by fig_sci_limited_label_curves."),
    "top10_capture_limited_label_server_full": ("main_results.csv; baseline_results.csv", "Top-10% Fake Capture", DATASETS, METHODS_CURVES, "Server-full legacy ranking curve; superseded by fig_sci_limited_label_ranking."),
    "topk_audit_curve": ("main_results.csv; baseline_results.csv", "Top-K Fake Capture", DATASETS, METHODS_CURVES, "Legacy audit curve; superseded by fig_sci_audit_curves."),
    "workload_reduction_comparison_server_full": ("main_results.csv; baseline_results.csv", "Workload Reduction", DATASETS, METHODS_CURVES, "Server-full legacy workload figure; superseded by fig_sci_moderation_utility."),
    "risk_score_distribution": ("outputs/main prediction CSVs", "Risk score distribution", DATASETS, "LLM-PDPL", "Legacy risk-score figure; superseded by fig_sci_risk_score_distribution."),
}


def load_manifest_metadata() -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    sci_manifest = RESULTS_DIR / "sci_result_figures_manifest.csv"
    if sci_manifest.exists():
        for row in pd.read_csv(sci_manifest).to_dict("records"):
            stem = Path(str(row["figure_file"])).stem
            meta[stem] = {
                "source_result_file_used": row.get("source_file", ""),
                "metrics_shown": row.get("metric", ""),
                "datasets_included": row.get("datasets", ""),
                "methods_included": row.get("methods", ""),
                "notes_or_limitations": row.get("notes", ""),
            }

    old_manifest = RESULTS_DIR / "paper_result_figures_manifest.csv"
    if old_manifest.exists():
        for row in pd.read_csv(old_manifest).to_dict("records"):
            stem = str(row["figure"])
            meta.setdefault(stem, {})
            meta[stem].update(
                {
                    "source_result_file_used": row.get("source", ""),
                    "metrics_shown": row.get("metric", ""),
                    "notes_or_limitations": "Older/simple figure from first result-figure generation; retained for traceability but superseded by SCI-style figures.",
                }
            )

    for stem, (source, metrics, datasets, methods, notes) in MANUAL_META.items():
        meta.setdefault(stem, {})
        meta[stem].update(
            {
                "source_result_file_used": source,
                "metrics_shown": metrics,
                "datasets_included": datasets,
                "methods_included": methods,
                "notes_or_limitations": notes,
            }
        )
    return meta


def scan_figures() -> dict[str, list[Path]]:
    files_by_stem: dict[str, list[Path]] = {}
    for folder in FIG_DIRS:
        if not folder.exists():
            continue
        for path in folder.iterdir():
            if not path.is_file() or path.suffix.lower() not in {".pdf", ".png"}:
                continue
            stem = path.stem
            if stem in {"motivation", "flowchart_cropped"}:
                continue
            is_result = (
                stem.startswith("fig")
                or stem.startswith("app")
                or stem in MANUAL_META
                or stem in {"ablation_results", "limited_label_curve", "topk_audit_curve", "risk_score_distribution"}
            )
            if is_result:
                files_by_stem.setdefault(stem, []).append(path)
    return files_by_stem


def infer_metadata(stem: str, meta: dict[str, dict[str, str]]) -> dict[str, str]:
    item = dict(meta.get(stem, {}))
    if not item.get("source_result_file_used"):
        if "ablation" in stem:
            item["source_result_file_used"] = "ablation_results.csv"
        elif "risk" in stem or "roc" in stem or "pr_curves" in stem or "confusion" in stem:
            item["source_result_file_used"] = "outputs prediction CSVs"
        elif any(key in stem for key in ["limited", "overall", "audit", "utility", "workload", "dataset", "top"]):
            item["source_result_file_used"] = "main_results.csv; baseline_results.csv"
        else:
            item["source_result_file_used"] = "unknown legacy result source"

    if not item.get("metrics_shown"):
        if "macro" in stem:
            item["metrics_shown"] = "Macro-F1"
        elif "fake_f1" in stem:
            item["metrics_shown"] = "Fake-F1"
        elif "prauc" in stem or "pr_" in stem:
            item["metrics_shown"] = "PR-AUC / PR curve"
        elif "roc" in stem:
            item["metrics_shown"] = "ROC"
        elif "audit" in stem or "topk" in stem or "top10" in stem:
            item["metrics_shown"] = "Top-K Fake Capture / Audit Precision"
        elif "utility" in stem:
            item["metrics_shown"] = "Expected Moderation Utility"
        elif "workload" in stem:
            item["metrics_shown"] = "Workload Reduction"
        elif "confusion" in stem:
            item["metrics_shown"] = "Confusion matrix"
        else:
            item["metrics_shown"] = "Experimental metric"

    item.setdefault("datasets_included", DATASETS)
    if not item.get("methods_included"):
        if "roc" in stem or "pr_curves" in stem or "confusion" in stem:
            item["methods_included"] = METHODS_LLM_ROBERTA
        elif "dataset_method" in stem:
            item["methods_included"] = METHODS_CORE
        elif "ablation" in stem:
            item["methods_included"] = "LLM-PDPL ablation variants"
        else:
            item["methods_included"] = METHODS_MAIN
    item.setdefault("notes_or_limitations", "Legacy or generated experimental result figure.")
    return item


def recommendation_for(stem: str) -> str:
    if stem in MAIN_RECOMMENDED:
        return "main text"
    if stem in APPENDIX_RECOMMENDED:
        return "appendix"
    if stem in APPENDIX_ALTERNATIVE:
        return "appendix alternative"
    legacy_stems = {
        "ablation_results",
        "limited_label_curve",
        "macro_f1_limited_label_server_full",
        "top10_capture_limited_label_server_full",
        "topk_audit_curve",
        "workload_reduction_comparison_server_full",
        "risk_score_distribution",
    }
    if stem in NOT_RECOMMENDED or stem in legacy_stems or stem.startswith("fig_"):
        return "not recommended / replaced"
    if stem.startswith("app_") and not stem.startswith("app_sci"):
        return "not recommended / replaced by SCI appendix version"
    return "appendix"


def section_for(stem: str) -> str:
    if stem in SECTION_MAP:
        return SECTION_MAP[stem]
    if stem.startswith("app") or recommendation_for(stem).startswith("appendix"):
        return "Appendix"
    if "overall" in stem:
        return "Section 6.1"
    if "limited" in stem:
        return "Section 6.2"
    if "ablation" in stem:
        return "Section 6.3"
    if any(key in stem for key in ["audit", "utility", "workload", "preservation"]):
        return "Section 6.4"
    if "dataset" in stem:
        return "Section 6.5 or Appendix"
    return "Appendix / not recommended"


def caption_for(stem: str) -> str:
    if stem in CAPTIONS:
        return CAPTIONS[stem]
    appendix_key = f"appendix/{stem}"
    if appendix_key in CAPTIONS:
        return CAPTIONS[appendix_key]
    if stem.startswith("fig_"):
        return "Older result figure; use the corresponding SCI-style replacement instead."
    if stem.startswith("app_"):
        return "Older appendix result figure; use the corresponding SCI-style appendix replacement instead."
    return "Experimental result visualization."


def build_rows() -> list[dict[str, str]]:
    meta = load_manifest_metadata()
    files_by_stem = scan_figures()
    rows: list[dict[str, str]] = []
    for stem in sorted(files_by_stem):
        paths = sorted(files_by_stem[stem], key=lambda p: str(p).lower())
        extensions = {path.suffix.lower() for path in paths}
        item = infer_metadata(stem, meta)
        source = item["source_result_file_used"]
        result_scope = "smoke-test results" if "smoke" in source.lower() or "smoke" in stem.lower() else "full server results"
        rows.append(
            {
                "figure_filename": stem,
                "full_path": "; ".join(str(path) for path in paths),
                "pdf_available": "yes" if ".pdf" in extensions else "no",
                "png_available": "yes" if ".png" in extensions else "no",
                "source_result_file_used": source,
                "metrics_shown": item["metrics_shown"],
                "datasets_included": item.get("datasets_included", DATASETS),
                "methods_included": item.get("methods_included", ""),
                "result_scope": result_scope,
                "recommendation": recommendation_for(stem),
                "suggested_manuscript_section": section_for(stem),
                "suggested_caption": caption_for(stem),
                "notes_or_limitations": item.get("notes_or_limitations", ""),
            }
        )
    return rows


def write_inventory(rows: list[dict[str, str]]) -> tuple[Path, Path]:
    csv_path = RESULTS_DIR / "complete_figure_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_path = OVERLEAF / "complete_figure_inventory.md"
    lines = [
        "# Complete Experimental Figure Inventory\n",
        f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} from existing figure files. No figures were regenerated.\n",
        "## Summary\n",
        f"- Unique experimental figure stems found: {len(rows)}",
        f"- Main-text recommended figures: {sum(1 for row in rows if row['recommendation'] == 'main text')}",
        f"- Appendix recommended/alternative figures: {sum(1 for row in rows if row['recommendation'].startswith('appendix'))}",
        f"- Not recommended or replaced figures: {sum(1 for row in rows if row['recommendation'].startswith('not recommended'))}",
        "- Non-result images such as motivation/workflow diagrams were intentionally excluded.\n",
        "## Inventory Table\n",
        "| Figure | PDF | PNG | Metrics | Recommendation | Section | Source | Notes |",
        "|---|---:|---:|---|---|---|---|---|",
    ]
    for row in rows:
        values = [
            row["figure_filename"],
            row["pdf_available"],
            row["png_available"],
            row["metrics_shown"],
            row["recommendation"],
            row["suggested_manuscript_section"],
            row["source_result_file_used"],
            row["notes_or_limitations"],
        ]
        safe = [value.replace("|", "\\|").replace("\n", " ") for value in values]
        lines.append(f"| `{safe[0]}` | {safe[1]} | {safe[2]} | {safe[3]} | {safe[4]} | {safe[5]} | {safe[6]} | {safe[7]} |")
    lines.append("\n## Detailed Paths\n")
    for row in rows:
        lines.append(f"### `{row['figure_filename']}`")
        lines.append(f"- Paths: {row['full_path']}")
        lines.append(f"- Caption: {row['suggested_caption']}")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return csv_path, md_path


def write_plan() -> Path:
    plan_path = OVERLEAF / "recommended_figure_plan.md"
    main_figs = [
        ("fig_sci_overall_performance_dotplot", "Section 6.1 Overall Fake Review Detection Performance", "Summarizes Macro-F1, Fake-F1, PR-AUC, and ROC-AUC in one compact comparison.", "Supports the claim that LLM-PDPL is strongest on balanced classification metrics while showing ranking metrics honestly.", "Complements the overall performance table by showing metric trade-offs visually."),
        ("fig_sci_limited_label_curves", "Section 6.2 Performance under Limited Labels", "Shows how Macro-F1 and Fake-F1 change from 5% to 100% known fake labels.", "Supports claims about robustness under scarce verified fake labels.", "Complements the limited-label table/curve values."),
        ("fig_sci_limited_label_ranking", "Section 6.2 or 6.4", "Shows PR-AUC and Top-10% Fake Capture under limited labels.", "Supports the ranking-oriented discussion and helps acknowledge where RoBERTa-base can be competitive or stronger.", "Complements moderation/ranking metrics in the tables."),
        ("fig_sci_ablation_impact", "Section 6.3 Ablation Study", "Shows performance drops relative to full LLM-PDPL.", "Supports module-contribution claims without hiding cases where drops are small.", "Complements the ablation table with an easier-to-read effect-size view."),
        ("fig_sci_audit_curves", "Section 6.4 Moderation-Oriented Evaluation", "Shows fake capture and audit precision under 5%, 10%, and 20% audit budgets.", "Supports operational audit-prioritization claims.", "Complements Top-K and audit precision columns."),
        ("fig_sci_moderation_utility", "Section 6.4 Moderation-Oriented Evaluation", "Shows expected moderation utility and workload reduction in one operational figure.", "Supports discussion of cost-sensitive moderation trade-offs.", "Complements utility/workload table values."),
    ]
    appendix_figs = [
        "fig_sci_preservation_tradeoff",
        "fig_sci_dataset_method_dotplot",
        "fig_sci_risk_score_distribution",
        "fig_sci_dataset_performance_gap",
        "fig_sci_dataset_method_lollipop",
        "app_sci_limited_macro_f1_by_dataset",
        "app_sci_limited_fake_f1_by_dataset",
        "app_sci_limited_prauc_by_dataset",
        "app_sci_ablation_impact_by_dataset",
        "app_sci_confusion_matrices",
        "app_sci_roc_curves",
        "app_sci_pr_curves",
    ]
    lines = [
        "# Recommended Figure Plan\n",
        "## Main-Text Figure Set\n",
        "Use 5-7 experimental result figures in the main text. The recommended concise set is six figures:\n",
    ]
    for stem, section, why, claim, complement in main_figs:
        lines.extend(
            [
                f"### `{stem}.pdf`",
                f"- Insert in: {section}",
                f"- Why main paper: {why}",
                f"- Claim supported: {claim}",
                f"- Complements: {complement}\n",
            ]
        )
    lines.append("## Appendix / Supplement Figures\n")
    for stem in appendix_figs:
        lines.append(f"- `{stem}.pdf`: {section_for(stem)}; {caption_for(stem)}")
    lines.extend(
        [
            "\n## Keep Out of Main Text\n",
            "- Older simple figures beginning with `fig_` should not be used when an improved `fig_sci_` replacement exists.",
            "- `fig_sci_dataset_method_heatmap` should be kept only for traceability; use `fig_sci_dataset_method_dotplot` instead.",
            "- Do not use smoke-test figures or any figure whose source cannot be tied to full server results.",
        ]
    )
    plan_path.write_text("\n".join(lines), encoding="utf-8")
    return plan_path


def write_replacement_map() -> Path:
    replacements = [
        ("fig_overall_performance", "fig_sci_overall_performance_dotplot", "fig:overall_performance", "fig:sci_overall_performance_dotplot", "Overall fake review detection performance.", CAPTIONS["fig_sci_overall_performance_dotplot"], "Section 6.1"),
        ("fig_limited_label_macro_f1", "fig_sci_limited_label_curves", "fig:limited_label_macro_f1", "fig:sci_limited_label_curves", "Macro-F1 under different known fake-label ratios.", CAPTIONS["fig_sci_limited_label_curves"], "Section 6.2"),
        ("fig_limited_label_fake_f1", "fig_sci_limited_label_curves", "fig:limited_label_fake_f1", "fig:sci_limited_label_curves", "Fake-F1 under different known fake-label ratios.", CAPTIONS["fig_sci_limited_label_curves"], "Section 6.2"),
        ("fig_limited_label_prauc", "fig_sci_limited_label_ranking", "fig:limited_label_prauc", "fig:sci_limited_label_ranking", "PR-AUC under different known fake-label ratios.", CAPTIONS["fig_sci_limited_label_ranking"], "Section 6.2 or 6.4"),
        ("fig_ablation_study", "fig_sci_ablation_impact", "fig:ablation_study", "fig:sci_ablation_impact", "Ablation study.", CAPTIONS["fig_sci_ablation_impact"], "Section 6.3"),
        ("fig_ablation_macro_f1", "fig_sci_ablation_impact", "fig:ablation_macro_f1", "fig:sci_ablation_impact", "Ablation Macro-F1.", CAPTIONS["fig_sci_ablation_impact"], "Section 6.3"),
        ("fig_ablation_fake_f1", "fig_sci_ablation_impact", "fig:ablation_fake_f1", "fig:sci_ablation_impact", "Ablation Fake-F1.", CAPTIONS["fig_sci_ablation_impact"], "Section 6.3"),
        ("fig_topk_audit_curve", "fig_sci_audit_curves", "fig:topk_audit_curve", "fig:sci_audit_curves", "Top-K fake capture under audit budgets.", CAPTIONS["fig_sci_audit_curves"], "Section 6.4"),
        ("fig_audit_precision_curve", "fig_sci_audit_curves", "fig:audit_precision_curve", "fig:sci_audit_curves", "Audit precision under audit budgets.", CAPTIONS["fig_sci_audit_curves"], "Section 6.4"),
        ("fig_preservation_detection_tradeoff", "fig_sci_preservation_tradeoff", "fig:preservation_detection_tradeoff", "fig:sci_preservation_tradeoff", "Real-review preservation and fake detection trade-off.", CAPTIONS["fig_sci_preservation_tradeoff"], "Section 6.4 or Appendix"),
        ("fig_expected_utility", "fig_sci_moderation_utility", "fig:expected_utility", "fig:sci_moderation_utility", "Expected moderation utility.", CAPTIONS["fig_sci_moderation_utility"], "Section 6.4"),
        ("fig_workload_reduction", "fig_sci_moderation_utility", "fig:workload_reduction", "fig:sci_moderation_utility", "Workload reduction comparison.", CAPTIONS["fig_sci_moderation_utility"], "Section 6.4"),
        ("fig_risk_score_distribution", "fig_sci_risk_score_distribution", "fig:risk_score_distribution", "fig:sci_risk_score_distribution", "Fake-risk score distribution.", CAPTIONS["fig_sci_risk_score_distribution"], "Appendix"),
        ("fig_dataset_method_heatmap", "fig_sci_dataset_method_dotplot", "fig:dataset_method_heatmap", "fig:dataset_method_dotplot", "Dataset-level Macro-F1 heatmap.", CAPTIONS["fig_sci_dataset_method_dotplot"], "Section 6.5 or Appendix"),
        ("fig_sci_dataset_method_heatmap", "fig_sci_dataset_method_dotplot", "fig:app_sci_dataset_method_heatmap", "fig:dataset_method_dotplot", "Dataset-level Macro-F1 for selected methods under the 20% known-fake-label setting.", "Dataset-level Macro-F1 of representative methods under the 20% known-fake-label setting. Each panel reports one dataset, allowing method rankings and cross-dataset variation to be compared without relying on color intensity.", "Section 6.5 or Appendix"),
        ("app_limited_label_macro_f1_by_dataset", "app_sci_limited_macro_f1_by_dataset", "fig:app_limited_label_macro_f1_by_dataset", "fig:app_sci_limited_macro_f1_by_dataset", "Per-dataset Macro-F1 limited-label curves.", CAPTIONS["appendix/app_sci_limited_macro_f1_by_dataset"], "Appendix"),
        ("app_limited_label_fake_f1_by_dataset", "app_sci_limited_fake_f1_by_dataset", "fig:app_limited_label_fake_f1_by_dataset", "fig:app_sci_limited_fake_f1_by_dataset", "Per-dataset Fake-F1 limited-label curves.", CAPTIONS["appendix/app_sci_limited_fake_f1_by_dataset"], "Appendix"),
        ("app_limited_label_prauc_by_dataset", "app_sci_limited_prauc_by_dataset", "fig:app_limited_label_prauc_by_dataset", "fig:app_sci_limited_prauc_by_dataset", "Per-dataset PR-AUC limited-label curves.", CAPTIONS["appendix/app_sci_limited_prauc_by_dataset"], "Appendix"),
        ("app_ablation_by_dataset_macro_f1", "app_sci_ablation_impact_by_dataset", "fig:app_ablation_by_dataset_macro_f1", "fig:app_sci_ablation_impact_by_dataset", "Per-dataset ablation Macro-F1.", CAPTIONS["appendix/app_sci_ablation_impact_by_dataset"], "Appendix"),
        ("app_confusion_matrices_llm_pdpl", "app_sci_confusion_matrices", "fig:app_confusion_matrices_llm_pdpl", "fig:app_sci_confusion_matrices", "Confusion matrices for LLM-PDPL.", CAPTIONS["appendix/app_sci_confusion_matrices"], "Appendix"),
        ("app_roc_curves_selected", "app_sci_roc_curves", "fig:app_roc_curves_selected", "fig:app_sci_roc_curves", "ROC curves for selected datasets.", CAPTIONS["appendix/app_sci_roc_curves"], "Appendix"),
        ("app_pr_curves_selected", "app_sci_pr_curves", "fig:app_pr_curves_selected", "fig:app_sci_pr_curves", "PR curves for selected datasets.", CAPTIONS["appendix/app_sci_pr_curves"], "Appendix"),
    ]
    path = OVERLEAF / "figure_replacement_map.md"
    lines = [
        "# Figure Replacement Map\n",
        "Use this map to replace older/simple figures with the improved SCI-style result figures. Do not change result numbers.\n",
        "| Old figure file | New figure file | Old label | Suggested new label | Old caption | Suggested new caption | Recommended section |",
        "|---|---|---|---|---|---|---|",
    ]
    for old, new, old_label, new_label, old_caption, new_caption, section in replacements:
        lines.append(f"| `{old}.pdf` | `{new}.pdf` | `{old_label}` | `{new_label}` | {old_caption} | {new_caption} | {section} |")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_prompt() -> str:
    return r"""You are the manuscript-writing agent for the LLM-PDPL fake-review detection paper.

Manuscript path:
D:\overleaf\overleaf-dss\main.tex

Figure folders:
D:\overleaf\overleaf-dss\figs
D:\overleaf\overleaf-dss\figs\appendix

Project/result path:
D:\jupter_notebook\PDPL-FRD

Important rules:
- Use only actual full server results and already generated figures.
- Do not fabricate numbers or interpretations.
- Do not use smoke-test figures or smoke-test metrics in the final manuscript.
- Do not overload the main text with too many figures.
- Use tables for exact values and figures for visual patterns/trade-offs.
- Keep captions concise; put interpretation in the Results text.
- Acknowledge trade-offs honestly, including cases where RoBERTa-base is stronger on ranking-oriented metrics.

Available inventory/report files:
- D:\jupter_notebook\PDPL-FRD\results\complete_figure_inventory.csv
- D:\overleaf\overleaf-dss\complete_figure_inventory.md
- D:\overleaf\overleaf-dss\recommended_figure_plan.md
- D:\overleaf\overleaf-dss\figure_replacement_map.md
- D:\overleaf\overleaf-dss\sci_result_figure_report.md

Recommended main-text experimental figures, by section:

Section 6.1 Overall Fake Review Detection Performance:
- Use `figs/fig_sci_overall_performance_dotplot.pdf`.
- Suggested label: `fig:sci_overall_performance_dotplot`.
- Suggested caption: `Multi-metric comparison under the 20\% known-fake-label setting.`
- Purpose: summarize Macro-F1, Fake-F1, PR-AUC, and ROC-AUC in one compact comparison. Discuss that LLM-PDPL is strongest where supported by Macro-F1/Fake-F1, while not overstating ranking metrics.

Section 6.2 Performance under Limited Labels:
- Use `figs/fig_sci_limited_label_curves.pdf`.
- Suggested label: `fig:sci_limited_label_curves`.
- Suggested caption: `Limited-label learning curves for Macro-F1 and Fake-F1.`
- Purpose: show how Macro-F1 and Fake-F1 change as known fake-label ratios increase from 5% to 100%.
- If the manuscript needs a ranking-focused figure in the main text, also use `figs/fig_sci_limited_label_ranking.pdf`; otherwise place it in the appendix.
- For `fig_sci_limited_label_ranking`, suggested label: `fig:sci_limited_label_ranking`; suggested caption: `Limited-label learning curves for PR-AUC and Top-10\% Fake Capture.`

Section 6.3 Ablation Study:
- Use `figs/fig_sci_ablation_impact.pdf`.
- Suggested label: `fig:sci_ablation_impact`.
- Suggested caption: `Ablation impact measured as performance drop relative to the full model.`
- Purpose: explain which components contribute to Macro-F1 and Fake-F1. Do not hide small or mixed effects. If a module removal improves a metric in any detailed result, describe that cautiously.

Section 6.4 Moderation-Oriented Evaluation:
- Use `figs/fig_sci_audit_curves.pdf`.
- Suggested label: `fig:sci_audit_curves`.
- Suggested caption: `Audit-oriented fake capture and precision curves under limited audit budgets.`
- Use `figs/fig_sci_moderation_utility.pdf`.
- Suggested label: `fig:sci_moderation_utility`.
- Suggested caption: `Expected moderation utility and workload reduction for selected methods.`
- Purpose: discuss operational value, manual audit budgets, workload reduction, and expected moderation utility. Be explicit that audit curves only include available 5%, 10%, and 20% budgets.
- Optional instead of or in addition to moderation utility, if space allows: `figs/fig_sci_preservation_tradeoff.pdf`, label `fig:sci_preservation_tradeoff`, caption `Trade-off between fake-review detection and real-review preservation.`

Section 6.5 Robustness and Additional Analysis, or Appendix:
- Use `figs/fig_sci_dataset_method_dotplot.pdf` if dataset-level variation is discussed in the main text; otherwise keep it in the appendix.
- Suggested label: `fig:dataset_method_dotplot`.
- Suggested caption: `Dataset-level Macro-F1 of representative methods under the 20\% known-fake-label setting. Each panel reports one dataset, allowing method rankings and cross-dataset variation to be compared without relying on color intensity.`
- Purpose: show dataset-level heterogeneity, whether LLM-PDPL is stable across datasets, and where RoBERTa-base or BERT-base is competitive.

Appendix figures to use as supporting material:
- `figs/fig_sci_limited_label_ranking.pdf` if not used in main text.
- `figs/fig_sci_preservation_tradeoff.pdf` if not used in main text.
- `figs/fig_sci_risk_score_distribution.pdf` for prediction-score separation.
- `figs/fig_sci_dataset_method_dotplot.pdf` if not used in main text.
- `figs/fig_sci_dataset_performance_gap.pdf` as an optional robustness/gap view.
- `figs/fig_sci_dataset_method_lollipop.pdf` only as an alternative view; do not use together with the dot plot unless needed.
- `figs/appendix/app_sci_limited_macro_f1_by_dataset.pdf`.
- `figs/appendix/app_sci_limited_fake_f1_by_dataset.pdf`.
- `figs/appendix/app_sci_limited_prauc_by_dataset.pdf`.
- `figs/appendix/app_sci_ablation_impact_by_dataset.pdf`.
- `figs/appendix/app_sci_confusion_matrices.pdf`.
- `figs/appendix/app_sci_roc_curves.pdf`.
- `figs/appendix/app_sci_pr_curves.pdf`.

Figures that should NOT be used in the main paper:
- Older/simple figures beginning with `fig_` when a `fig_sci_` replacement exists.
- `fig_sci_dataset_method_heatmap.pdf`; replace it with `fig_sci_dataset_method_dotplot.pdf`.
- `fig_dataset_method_heatmap.pdf`; replace it with `fig_sci_dataset_method_dotplot.pdf`.
- Old single-metric limited-label curves if the two-panel SCI curve is used.
- Old standalone expected-utility/workload figures if `fig_sci_moderation_utility.pdf` is used.
- Any figure that cannot be traced to full server results.

Replacement instructions:
- Replace `fig_overall_performance.pdf` with `fig_sci_overall_performance_dotplot.pdf`.
- Replace `fig_limited_label_macro_f1.pdf` and `fig_limited_label_fake_f1.pdf` with `fig_sci_limited_label_curves.pdf`.
- Replace `fig_limited_label_prauc.pdf` and old Top-10 capture curves with `fig_sci_limited_label_ranking.pdf`.
- Replace `fig_ablation_study.pdf`, `fig_ablation_macro_f1.pdf`, and `fig_ablation_fake_f1.pdf` with `fig_sci_ablation_impact.pdf`.
- Replace `fig_topk_audit_curve.pdf` and `fig_audit_precision_curve.pdf` with `fig_sci_audit_curves.pdf`.
- Replace `fig_expected_utility.pdf` and `fig_workload_reduction.pdf` with `fig_sci_moderation_utility.pdf`.
- Replace `fig_risk_score_distribution.pdf` with `fig_sci_risk_score_distribution.pdf`.
- Replace `fig_sci_dataset_method_heatmap.pdf` or `fig_dataset_method_heatmap.pdf` with `fig_sci_dataset_method_dotplot.pdf`.

Results text guidance:
- Interpret each figure using actual values from the result CSVs or already generated aggregate tables.
- Do not say LLM-PDPL is best on every metric unless the tables prove it.
- Explicitly acknowledge that RoBERTa-base is stronger on some ranking-oriented metrics where supported, especially PR-AUC, ROC-AUC, Top-10% Fake Capture, Audit Precision@10%, or workload reduction.
- Emphasize LLM-PDPL where supported by Macro-F1, Fake-F1, expected moderation utility, or balanced moderation objectives.
- Explain trade-offs across classification quality, ranking quality, real-review preservation, false positives, audit precision, workload reduction, and expected moderation utility.
- For limited-label results, discuss whether the advantage is larger at low known-fake-label ratios and narrows as supervision increases, but only if supported by the actual curves/tables.
- For the dataset-level dot plot, discuss dataset heterogeneity and method-ranking variation directly, not heatmap color intensity.

Caption guidance:
- Keep captions concise and descriptive.
- Do not put long interpretation or unsupported claims in captions.
- Use consistent terminology: LLM-PDPL, RoBERTa-base, BERT-base, TF-IDF+LR, TextCNN, BiLSTM, Self-training.
- Ensure every figure has a unique `\label{...}` and every inserted figure is referenced in the text.

Table/figure balance:
- Do not duplicate too much information between tables and figures.
- Use tables for exact numerical values and figures for trends, trade-offs, or cross-dataset variation.
- If a table is large or per-dataset, consider moving it to the appendix and referring to the visual pattern in the main text.

LaTeX checks before finishing:
- Compile `D:\overleaf\overleaf-dss\main.tex`.
- Check that every inserted figure path exists.
- Check that all labels are unique.
- Check that every figure is referenced in text.
- Remove old unused references to replaced figures.
- Avoid duplicate captions and avoid overloading the main text with too many result figures.
- Do not change numerical results.
"""


def write_prompt() -> Path:
    path = OVERLEAF / "prompt_for_manuscript_agent_figures.txt"
    path.write_text(build_prompt(), encoding="utf-8")
    return path


def main() -> None:
    rows = build_rows()
    csv_path, md_path = write_inventory(rows)
    plan_path = write_plan()
    replacement_path = write_replacement_map()
    prompt_path = write_prompt()
    print(f"inventory_rows={len(rows)}")
    print(f"main_recommended={sum(1 for row in rows if row['recommendation'] == 'main text')}")
    print(f"appendix_recommended={sum(1 for row in rows if row['recommendation'].startswith('appendix'))}")
    print(f"csv={csv_path}")
    print(f"md={md_path}")
    print(f"plan={plan_path}")
    print(f"replacement={replacement_path}")
    print(f"prompt={prompt_path}")


if __name__ == "__main__":
    main()
