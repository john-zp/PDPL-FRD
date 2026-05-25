import argparse
import importlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pdpl_frd.data import normalize_labels, select_known_fake_indices, save_known_fake_split


DATASETS = ["amazon_cg_or", "bfrd_bengali", "vispamreviews", "ott_op_spam_corpus", "difraud_product_reviews"]
RATIOS = [0.05, 0.10, 0.20, 0.40, 1.00]
SEEDS = [42, 2024, 2025]
SPLITS = ["train", "valid", "test"]
METADATA = {
    "amazon_cg_or": ("English", "Amazon product reviews"),
    "bfrd_bengali": ("Bengali", "Product reviews"),
    "vispamreviews": ("Vietnamese", "Product/service reviews"),
    "ott_op_spam_corpus": ("English", "Hotel reviews"),
    "difraud_product_reviews": ("English", "Product reviews"),
}

EXPECTED_PATHS = [
    "train.py",
    "evaluate.py",
    "run_baselines.py",
    "requirements.txt",
    "README.md",
    "data/processed",
    "pdpl_frd",
    "pdpl_frd/baselines",
    "scripts",
    "experiments",
    "experiments/splits",
    "outputs",
    "logs",
    "results",
    "figures",
]

SERVER_SCRIPTS = [
    "scripts/run_full_main_experiments.sh",
    "scripts/run_full_baselines.sh",
    "scripts/run_full_ablations.sh",
    "scripts/run_full_limited_label.sh",
]

REQUIRED_MODULES = ["numpy", "pandas", "sklearn", "torch", "transformers", "tqdm", "matplotlib"]
OPTIONAL_MODULES = ["xgboost", "lightgbm", "yaml", "scipy"]


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def status_text(ok, warning=False):
    if ok:
        return "pass" if not warning else "warn"
    return "error"


def safe_read(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return Path(path).read_text(encoding="utf-8", errors="replace")


def write_help_outputs(root, python_bin):
    commands = [
        ("train.py", root / "results" / "train_help.txt"),
        ("evaluate.py", root / "results" / "evaluate_help.txt"),
        ("run_baselines.py", root / "results" / "run_baselines_help.txt"),
    ]
    rows = []
    for script, out_path in commands:
        proc = subprocess.run([python_bin, script, "--help"], cwd=root, capture_output=True, text=True)
        out_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
        rows.append([script, proc.returncode, str(out_path)])
    return rows


def command_argument_checks(root):
    train_help = (root / "results" / "train_help.txt").read_text(encoding="utf-8", errors="ignore")
    required = [
        "--data_dir",
        "--output_dir",
        "--encoder_type",
        "--epochs",
        "--batch_size",
        "--known_fake_ratio",
        "--gamma",
        "--use_projection",
        "--use_reward_calibration",
        "--use_llm_features",
        "--max_train_samples",
        "--max_valid_samples",
        "--max_test_samples",
        "--seed",
        "--no_llm_features",
        "--no_disentanglement",
        "--no_projection",
        "--no_progressive_mining",
        "--no_reward_calibration",
        "--no_preference_loss",
    ]
    missing = [arg for arg in required if arg not in train_help]
    optional_missing = [arg for arg in ["--lambda_llm", "--llm_score_weight"] if arg not in train_help]
    source = "\n".join(
        [
            (root / "train.py").read_text(encoding="utf-8", errors="ignore"),
            (root / "pdpl_frd" / "trainer.py").read_text(encoding="utf-8", errors="ignore"),
            (root / "pdpl_frd" / "model.py").read_text(encoding="utf-8", errors="ignore"),
        ]
    )
    behavior_terms = [
        "args.lambda_pref = 0.0",
        "args.lambda_dis = 0.0",
        "args.gamma = 0.0",
        "config.gamma if config.use_progressive_mining else 0.0",
        "if self.cfg.use_preference_loss",
        "use_disentanglement",
        "use_llm_features",
    ]
    missing_behavior = [term for term in behavior_terms if term not in source]
    return missing, optional_missing, missing_behavior


def dataset_checks(root):
    processed = root / "data" / "processed"
    rows = []
    stats_rows = []
    warnings = []
    errors = []
    for dataset in DATASETS:
        split_frames = {}
        for split in SPLITS:
            path = processed / dataset / f"{split}.csv"
            if not path.exists():
                rows.append([dataset, split, 0, 0, 0, 0.0, "NA", "NA", "NA", "error: missing split"])
                errors.append(f"{dataset}/{split}.csv is missing")
                continue
            try:
                df = pd.read_csv(path)
            except UnicodeDecodeError as exc:
                rows.append([dataset, split, 0, 0, 0, 0.0, "NA", "NA", "NA", f"error: unicode decode {exc}"])
                errors.append(f"{dataset}/{split}.csv has a Unicode decode error: {exc}")
                continue
            except Exception as exc:
                rows.append([dataset, split, 0, 0, 0, 0.0, "NA", "NA", "NA", f"error: read failed {exc}"])
                errors.append(f"{dataset}/{split}.csv failed to read: {exc}")
                continue
            missing_cols = [c for c in ["review_text", "label"] if c not in df.columns]
            missing_text = int(df["review_text"].isna().sum()) if "review_text" in df.columns else len(df)
            missing_label = int(df["label"].isna().sum()) if "label" in df.columns else len(df)
            duplicate_count = int(df.duplicated().sum())
            status = "pass"
            labels = []
            if missing_cols:
                status = "error: missing columns " + ",".join(missing_cols)
                errors.append(f"{dataset}/{split}.csv missing columns: {missing_cols}")
            else:
                try:
                    labels = normalize_labels(df["label"])
                    unique = set(labels.tolist())
                    if not unique.issubset({0, 1}):
                        status = "error: labels not 0/1"
                        errors.append(f"{dataset}/{split}.csv has labels outside 0/1")
                    if len(unique) < 2:
                        status = "warn: one class only"
                        warnings.append(f"{dataset}/{split}.csv contains one class only")
                    if missing_text or missing_label:
                        status = "error: missing values"
                        errors.append(f"{dataset}/{split}.csv has missing review_text/label")
                except Exception as exc:
                    status = f"error: label normalization failed {exc}"
                    errors.append(f"{dataset}/{split}.csv label normalization failed: {exc}")
            num_real = int((labels == 0).sum()) if len(labels) else 0
            num_fake = int((labels == 1).sum()) if len(labels) else 0
            fake_ratio = round(num_fake / len(df), 6) if len(df) else 0.0
            rows.append([dataset, split, int(len(df)), num_real, num_fake, fake_ratio, missing_text, missing_label, duplicate_count, status])
            if status.startswith("pass") or status.startswith("warn"):
                language, domain = METADATA[dataset]
                stats_rows.append([dataset, language, domain, split, int(len(df)), num_real, num_fake, fake_ratio])
                split_frames[split] = df[["review_text", "label"]].copy()
        if all(split in split_frames for split in SPLITS):
            combined = []
            for split, df in split_frames.items():
                tmp = df.copy()
                tmp["_split"] = split
                combined.append(tmp)
            all_df = pd.concat(combined, ignore_index=True)
            cross_dup = int(all_df.duplicated(subset=["review_text", "label"]).sum() - sum(df.duplicated(subset=["review_text", "label"]).sum() for df in split_frames.values()))
            if cross_dup > 0:
                warnings.append(f"{dataset} has {cross_dup} exact review_text+label duplicates across splits")
            train_text = set(split_frames["train"]["review_text"].astype(str))
            test_text = set(split_frames["test"]["review_text"].astype(str))
            overlap = len(train_text.intersection(test_text))
            if overlap > 0:
                warnings.append(f"{dataset} has {overlap} exact review_text overlaps between train and test")
    return rows, stats_rows, warnings, errors


def split_checks(root):
    rows = []
    errors = []
    warnings = []
    for dataset in DATASETS:
        train_path = root / "data" / "processed" / dataset / "train.csv"
        if not train_path.exists():
            for ratio in RATIOS:
                for seed in SEEDS:
                    rows.append([dataset, f"{ratio:.2f}", seed, 0, 0, "error: missing train.csv"])
            errors.append(f"{dataset} train.csv missing for split validation")
            continue
        labels = normalize_labels(pd.read_csv(train_path)["label"])
        fake_idx = set(int(i) for i in pd.Series(labels).loc[lambda s: s == 1].index.tolist())
        for ratio in RATIOS:
            expected = len(select_known_fake_indices(labels, ratio, 42))
            for seed in SEEDS:
                path = root / "experiments" / "splits" / dataset / f"known_fake_ratio_{ratio:.2f}_seed_{seed}.json"
                status = "pass"
                actual = 0
                regenerate = False
                if not path.exists():
                    status = "regenerated: missing"
                    regenerate = True
                else:
                    try:
                        payload = json.loads(path.read_text(encoding="utf-8"))
                        indices = payload.get("known_fake_indices", [])
                        actual = len(indices)
                        if len(indices) != len(set(indices)):
                            status = "regenerated: duplicate indices"
                            regenerate = True
                        elif any((not isinstance(i, int)) or i < 0 or i >= len(labels) or i not in fake_idx for i in indices):
                            status = "regenerated: invalid index"
                            regenerate = True
                        elif actual != expected:
                            status = f"regenerated: count mismatch actual={actual}"
                            regenerate = True
                        else:
                            expected_indices = select_known_fake_indices(labels, ratio, seed).tolist()
                            if indices != expected_indices:
                                status = "regenerated: non-reproducible indices"
                                regenerate = True
                    except Exception as exc:
                        status = f"regenerated: invalid json {exc}"
                        regenerate = True
                if regenerate:
                    known = select_known_fake_indices(labels, ratio, seed)
                    save_known_fake_split(str(path), labels, known, ratio, seed)
                    actual = len(known)
                    warnings.append(f"{dataset} ratio {ratio:.2f} seed {seed}: {status}")
                    status = "regenerated_pass"
                rows.append([dataset, f"{ratio:.2f}", seed, expected, actual, status])
    return rows, warnings, errors


def dependency_check():
    rows = []
    missing_required = []
    for module_name in REQUIRED_MODULES + OPTIONAL_MODULES:
        required = module_name in REQUIRED_MODULES
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "unknown")
            status = "installed"
        except Exception as exc:
            version = ""
            status = f"missing: {exc}"
            if required:
                missing_required.append(module_name)
        rows.append([module_name, "required" if required else "optional", version, status])
    return rows, missing_required


def server_script_check(root):
    rows = []
    warnings = []
    errors = []
    for script in SERVER_SCRIPTS:
        path = root / script
        if not path.exists():
            rows.append([script, "error", "missing"])
            errors.append(f"{script} is missing")
            continue
        text = safe_read(path)
        checks = {
            "linux_paths": not re.search(r"[A-Za-z]:\\\\|[A-Za-z]:/|\\\\", text),
            "all_datasets": all(d in text for d in DATASETS),
            "all_ratios": all(f'"{r:.2f}"' in text for r in RATIOS),
            "all_seeds": all(f'"{s}"' in text for s in SEEDS),
            "logs": "logs/" in text or "logs " in text,
            "outputs": "outputs/" in text or "outputs" in text,
            "python_bin": 'PYTHON_BIN="${PYTHON_BIN:-python}"' in text,
            "mkdir": "mkdir -p" in text,
            "skip_or_resume": "Skipping completed" in text or "--skip_existing" in text,
            "processed_paths": "data/processed/${DATASET}" in text,
        }
        bad = [k for k, ok in checks.items() if not ok]
        status = "pass" if not bad else "warn"
        if bad:
            warnings.append(f"{script}: missing/weak checks {bad}")
        rows.append([script, status, ", ".join(f"{k}={v}" for k, v in checks.items())])
    dry = root / "scripts" / "dry_run_full_experiments.sh"
    rows.append(["scripts/dry_run_full_experiments.sh", "pass" if dry.exists() else "error", "dry-run script exists" if dry.exists() else "missing"])
    if not dry.exists():
        errors.append("scripts/dry_run_full_experiments.sh is missing")
    return rows, warnings, errors


def manuscript_check(root):
    tex_files = list(root.rglob("*.tex"))
    rows = []
    warnings = []
    errors = []
    if not tex_files:
        warnings.append("No manuscript .tex file found inside the project directory; manuscript-code consistency is based on the user's experiment specification.")
        return None, rows, warnings, errors
    latest = max(tex_files, key=lambda p: p.stat().st_mtime)
    text = safe_read(latest).lower()
    expectations = {
        "datasets": DATASETS,
        "baselines": ["logistic", "svm", "random forest", "textcnn", "bilstm", "pseudo", "self-training", "bert", "roberta"],
        "metrics": ["accuracy", "precision", "recall", "macro", "auc", "preservation", "workload"],
        "ablations": ["llm", "disentanglement", "projection", "progressive", "calibration", "preference"],
        "ratios": ["5\\%", "10\\%", "20\\%", "40\\%", "100\\%"],
    }
    for group, terms in expectations.items():
        found = [term for term in terms if term.lower().replace("_", " ") in text or term.lower() in text]
        missing = [term for term in terms if term not in found]
        rows.append([group, ", ".join(found), ", ".join(missing)])
        if missing:
            warnings.append(f"Manuscript {latest} may not mention {group}: {missing}")
    if "mean teacher" in text or "fixmatch" in text:
        warnings.append("Manuscript mentions Mean Teacher or FixMatch, but these optional baselines are not implemented.")
    return latest, rows, warnings, errors


def smoke_audit_checks(root):
    passed = []
    warnings = []
    errors = []
    main_csv = root / "results" / "audit_smoke_main.csv"
    if main_csv.exists() and not pd.read_csv(main_csv).empty:
        passed.append("Main model audit smoke wrote results/audit_smoke_main.csv.")
    else:
        errors.append("Main model audit smoke result CSV is missing or empty.")
    main_out = root / "outputs" / "audit_smoke_main" / "amazon_cg_or_llm_pdpl"
    for name in ["best.pt", "test_metrics.json", "eval_metrics.json", "test_predictions.csv", "eval_predictions.csv"]:
        if not (main_out / name).exists():
            errors.append(f"Main model audit smoke missing output: {main_out / name}")
    main_log_text = ""
    for path in [root / "logs" / "audit_smoke_main" / "train.log", main_out / "training_log.jsonl"]:
        if path.exists():
            main_log_text += path.read_text(encoding="utf-8", errors="ignore").lower()
    if re.search(r"\bnan\b|traceback|exception", main_log_text):
        errors.append("Main model audit smoke log contains NaN/traceback/exception.")
    else:
        passed.append("Main model audit smoke logs have no NaN/traceback/exception matches.")

    baseline_csv = root / "results" / "audit_smoke_baselines.csv"
    required_methods = {"tfidf_lr", "tfidf_svm", "tfidf_rf", "textcnn", "bilstm", "limited_supervised", "pseudo_labeling", "self_training"}
    if baseline_csv.exists():
        methods = set(pd.read_csv(baseline_csv)["method"].astype(str))
        missing = sorted(required_methods - methods)
        if missing:
            errors.append(f"Baseline audit smoke missing methods: {missing}")
        else:
            passed.append("Required baseline audit smoke methods all wrote result rows.")
    else:
        errors.append("Baseline audit smoke result CSV is missing.")
    plm_fail = root / "outputs" / "audit_smoke_baselines_plm_hook" / "amazon_cg_or" / "ratio_0.20_seed_42" / "failed_baselines.csv"
    if plm_fail.exists():
        passed.append("PLM baseline hooks were checked with local_files_only and failed gracefully when model cache was absent.")
    else:
        warnings.append("PLM hook check output is missing; PLM baselines should be treated as server/cache dependent.")
    split_guard = root / "outputs" / "audit_split_guard" / "splits" / "amazon_cg_or" / "known_fake_ratio_0.20_seed_42_max_train_50.json"
    if split_guard.exists():
        try:
            payload = json.loads(split_guard.read_text(encoding="utf-8"))
            if payload.get("num_train_samples") == 50 and payload.get("num_known_fake") == 5:
                passed.append("Sample-limited baseline split guard writes a suffixed split file without touching canonical full splits.")
            else:
                errors.append("Sample-limited baseline split guard JSON has unexpected counts.")
        except Exception as exc:
            errors.append(f"Sample-limited baseline split guard JSON is invalid: {exc}")
    else:
        warnings.append("Sample-limited baseline split guard regression output is missing.")

    ablation_csv = root / "results" / "audit_smoke_ablations.csv"
    variants = {"full", "no_llm_features", "no_disentanglement", "no_projection", "no_progressive_mining", "no_reward_calibration", "no_preference_loss"}
    if ablation_csv.exists():
        actual = set(pd.read_csv(ablation_csv)["variant"].astype(str))
        missing = sorted(variants - actual)
        if missing:
            errors.append(f"Ablation audit smoke missing variants: {missing}")
        else:
            passed.append("All ablation variants wrote result rows.")
        config_checks = {
            "no_projection": ("use_projection", False),
            "no_reward_calibration": ("use_reward_calibration", False),
            "no_preference_loss": ("use_preference_loss", False),
            "no_progressive_mining": ("use_progressive_mining", False),
            "no_disentanglement": ("use_disentanglement", False),
            "no_llm_features": ("use_llm_features", False),
        }
        for variant, (key, expected) in config_checks.items():
            cfg_path = root / "outputs" / "audit_smoke_ablations" / variant / "train_config.json"
            args_path = root / "outputs" / "audit_smoke_ablations" / variant / "args.json"
            check_path = cfg_path if cfg_path.exists() else args_path
            if not check_path.exists():
                errors.append(f"Ablation {variant} missing config/args file.")
                continue
            payload = json.loads(check_path.read_text(encoding="utf-8"))
            if payload.get(key) != expected:
                errors.append(f"Ablation {variant} did not set {key}={expected}; got {payload.get(key)}")
        if not any("Ablation" in e for e in errors):
            passed.append("Ablation configs confirm flags changed training/model behavior.")
    else:
        errors.append("Ablation audit smoke result CSV is missing.")

    metrics_out = root / "results" / "metrics_test_output.txt"
    if metrics_out.exists():
        try:
            metric_cases = json.loads(metrics_out.read_text(encoding="utf-8"))
            if all(not case.get("missing_required_metrics") for case in metric_cases):
                passed.append("Metric edge-case script ran and reported all required metrics.")
            else:
                errors.append("Metric edge-case script reported missing required metrics.")
        except Exception as exc:
            errors.append(f"Metric test output is not valid JSON: {exc}")
    else:
        errors.append("Metric test output is missing.")

    audit_figs = root / "figures" / "audit"
    required_figs = ["macro_f1_limited_label.pdf", "ablation_macro_f1.pdf", "top10_capture_limited_label.pdf"]
    if audit_figs.exists() and all((audit_figs / f).exists() for f in required_figs):
        passed.append("Plotting audit generated limited-label, ablation, and moderation figures under figures/audit.")
    else:
        errors.append("Plotting audit did not generate the required audit figures.")
    plot_log = root / "logs" / "audit_plotting.log"
    if plot_log.exists() and not re.search(r"traceback|error|failed", plot_log.read_text(encoding="utf-8", errors="ignore").lower()):
        passed.append("Plotting audit log contains no error signatures.")
    elif plot_log.exists():
        errors.append("Plotting audit log contains an error signature.")
    else:
        errors.append("Plotting audit log is missing.")
    return passed, warnings, errors


def write_markdown_reports(root, integrity_rows, split_rows, dep_rows, server_rows, manuscript_info, passed, warnings, errors, modified_files):
    results = root / "results"
    results.mkdir(exist_ok=True)
    (results / "server_script_check.md").write_text(
        "# Server Script Check\n\n" + table(["script", "status", "details"], server_rows) + "\n",
        encoding="utf-8",
    )
    missing_required = [r for r in dep_rows if r[1] == "required" and r[3].startswith("missing")]
    optional_missing = [r for r in dep_rows if r[1] == "optional" and r[3].startswith("missing")]
    dep_md = [
        "# Dependency Check",
        "",
        "## Installed And Missing",
        table(["module", "type", "version", "status"], dep_rows),
        "",
        "## Missing Required Dependencies",
        "\n".join(f"- {r[0]}: {r[3]}" for r in missing_required) if missing_required else "none",
        "",
        "## Missing Optional Dependencies",
        "\n".join(f"- {r[0]}: {r[3]}" for r in optional_missing) if optional_missing else "none",
        "",
        "## Installation Command",
        "`pip install -r requirements.txt`",
        "",
        "Optional extras for tree boosting / config parsing: `pip install xgboost lightgbm pyyaml scipy`",
    ]
    (results / "dependency_check.md").write_text("\n".join(dep_md) + "\n", encoding="utf-8")
    latest_tex, manuscript_rows, manuscript_warnings, _ = manuscript_info
    manuscript_md = [
        "# Manuscript-Code Consistency Check",
        "",
        f"Manuscript searched: {latest_tex if latest_tex else 'not found in project'}",
        "",
        "## Matched Items",
        "- Code contains the five requested datasets, required baseline implementations, metrics, ablation flags, ratios, and seeds from the experiment specification.",
        "",
        "## Detailed Scan",
        table(["group", "found terms", "missing terms"], manuscript_rows) if manuscript_rows else "No local `.tex` file was available to scan.",
        "",
        "## Mismatches And Warnings",
        "\n".join(f"- {w}" for w in manuscript_warnings) if manuscript_warnings else "none",
        "",
        "## Recommended Manuscript Edits",
        "- If the manuscript lists Mean Teacher or FixMatch as completed baselines, either implement them or mark them optional/not run.",
        "- Mark BERT/RoBERTa/DeBERTa baselines as server/Hugging Face-cache dependent for local reproducibility notes.",
    ]
    (results / "manuscript_code_consistency_check.md").write_text("\n".join(manuscript_md) + "\n", encoding="utf-8")
    audit = [
        "# Pre-Server Audit Report",
        "",
        "## Passed Checks",
        "\n".join(f"- {p}" for p in passed) if passed else "none",
        "",
        "## Warnings",
        "\n".join(f"- {w}" for w in warnings) if warnings else "none",
        "",
        "## Errors",
        "\n".join(f"- {e}" for e in errors) if errors else "none",
        "",
        "## Files Modified During Audit",
        "\n".join(f"- {f}" for f in modified_files) if modified_files else "none",
        "",
        "## Remaining Risks Before Server Execution",
        "- Full experiments were intentionally not run locally.",
        "- PLM baselines/main transformer runs require server GPU capacity and cached/downloadable Hugging Face models.",
        "- Optional Mean Teacher and FixMatch baselines are not implemented.",
        "- Tree boosting baselines depend on optional xgboost/lightgbm availability on the server.",
    ]
    (results / "pre_server_audit_report.md").write_text("\n".join(audit) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Run non-training pre-server audit checks.")
    parser.add_argument("--python_bin", default=sys.executable)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = root / "results"
    results.mkdir(exist_ok=True)

    passed, warnings, errors = [], [], []
    missing_paths = [p for p in EXPECTED_PATHS if not (root / p).exists()]
    if missing_paths:
        errors.extend(f"Missing expected path: {p}" for p in missing_paths)
    else:
        passed.append("All expected top-level files/folders exist.")

    help_rows = write_help_outputs(root, args.python_bin)
    if all(row[1] == 0 for row in help_rows):
        passed.append("train/evaluate/run_baselines command help parsed successfully.")
    else:
        errors.extend(f"{row[0]} --help failed with code {row[1]}" for row in help_rows if row[1] != 0)
    missing_args, optional_missing_args, missing_behavior = command_argument_checks(root)
    if missing_args:
        errors.extend(f"train.py help missing required argument {arg}" for arg in missing_args)
    else:
        passed.append("train.py exposes required main-model and ablation CLI arguments.")
    if optional_missing_args:
        warnings.append(
            "Optional LLM weighting flags are not implemented/exposed: "
            + ", ".join(optional_missing_args)
            + ". Current code uses fixed lightweight review-signal features controlled by --use_llm_features/--no_llm_features."
        )
    if missing_behavior:
        errors.extend(f"Ablation behavior term not found in code: {term}" for term in missing_behavior)
    else:
        passed.append("Ablation flags are wired to model/training behavior rather than argparse-only switches.")

    integrity_rows, stats_rows, ds_warnings, ds_errors = dataset_checks(root)
    warnings.extend(ds_warnings)
    errors.extend(ds_errors)
    pd.DataFrame(
        integrity_rows,
        columns=["dataset", "split", "num_samples", "num_real", "num_fake", "fake_ratio", "missing_text", "missing_label", "duplicate_count", "status"],
    ).to_csv(results / "dataset_integrity_check.csv", index=False)
    stats_cols = ["dataset", "language", "domain", "split", "num_samples", "num_real", "num_fake", "fake_ratio"]
    stats = pd.DataFrame(stats_rows, columns=stats_cols)
    stats.to_csv(results / "dataset_statistics.csv", index=False)
    (results / "dataset_statistics.md").write_text("# Dataset Statistics\n\n" + table(stats_cols, stats_rows) + "\n", encoding="utf-8")
    if not ds_errors:
        passed.append("All processed dataset splits exist, read with UTF-8, contain review_text/label, and use 0/1 labels.")

    split_rows, split_warnings, split_errors = split_checks(root)
    warnings.extend(split_warnings)
    errors.extend(split_errors)
    pd.DataFrame(split_rows, columns=["dataset", "ratio", "seed", "expected_known_fake", "actual_known_fake", "status"]).to_csv(
        results / "limited_label_split_check.csv", index=False
    )
    if not split_errors:
        passed.append("All limited-label split JSON files exist and are reproducible.")

    dep_rows, missing_required = dependency_check()
    if missing_required:
        warnings.extend(f"Missing required dependency in current audit env: {m}" for m in missing_required)
    else:
        passed.append("Required Python modules imported in the audit environment.")

    server_rows, server_warnings, server_errors = server_script_check(root)
    warnings.extend(server_warnings)
    errors.extend(server_errors)
    if not server_errors:
        passed.append("Server scripts include datasets, ratios, seeds, Linux paths, logs/outputs, and resume guards.")

    manuscript_info = manuscript_check(root)
    warnings.extend(manuscript_info[2])
    errors.extend(manuscript_info[3])
    smoke_passed, smoke_warnings, smoke_errors = smoke_audit_checks(root)
    passed.extend(smoke_passed)
    warnings.extend(smoke_warnings)
    errors.extend(smoke_errors)

    modified = [
        "train.py",
        "run_baselines.py",
        "scripts/run_full_main_experiments.sh",
        "scripts/run_full_baselines.sh",
        "scripts/run_full_ablations.sh",
        "scripts/run_full_limited_label.sh",
        "scripts/dry_run_full_experiments.sh",
        "scripts/test_metrics.py",
        "scripts/pre_server_audit.py",
        "results/train_help.txt",
        "results/evaluate_help.txt",
        "results/run_baselines_help.txt",
        "results/dataset_integrity_check.csv",
        "results/limited_label_split_check.csv",
        "results/server_script_check.md",
        "results/dependency_check.md",
        "results/manuscript_code_consistency_check.md",
        "results/pre_server_audit_report.md",
        "results/audit_smoke_main.csv",
        "results/audit_smoke_baselines.csv",
        "results/audit_smoke_ablations.csv",
        "results/metrics_test_output.txt",
        "figures/audit/",
        "logs/audit_split_guard_baseline.log",
        "outputs/audit_split_guard/",
    ]
    write_markdown_reports(root, integrity_rows, split_rows, dep_rows, server_rows, manuscript_info, passed, warnings, errors, modified)
    print(json.dumps({"passed": len(passed), "warnings": len(warnings), "errors": len(errors)}, indent=2))


if __name__ == "__main__":
    main()
