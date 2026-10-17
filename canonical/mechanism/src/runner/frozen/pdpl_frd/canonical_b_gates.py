"""Protocol-B duplicate gates over observed-only inputs and sealed artifacts.

The established A gate's complete per-run and cross-run checks are reused
unchanged. These wrappers replace only job/line bindings and add B2's separate
file-access audit. They never open the hidden-label vault or original CSVs.
"""
import copy
from pathlib import Path

from .canonical_a_gates import _read, _replicate, _equal_pair
from .canonical_b_data import load_inputs, input_relative_paths
from .canonical_b_pdpl import ALLOWED_CONFIGURATIONS, source_hashes as pdpl_source_hashes
from .canonical_runtime import file_sha256, write_json

STAGE_ID = "canonical_B_mixed_20260917"
REPLICATES = ("replicate_1", "replicate_2")
METHODS = ("paper_spec_pdpl", "ce_known_label_balanced")


def _stage_api():
    from . import canonical_b_stage
    return canonical_b_stage


def _location(api, pair_dir, method, dataset, seed):
    if method not in METHODS or type(seed) is not int or (dataset, seed) not in ALLOWED_CONFIGURATIONS:
        raise ValueError("Only B1/B2 at the six frozen mixed-pool identities are allowed")
    pair = Path(pair_dir).resolve()
    if pair != (api.output_base(dataset, seed) / method).resolve() or not pair.is_dir():
        raise ValueError("B gate requires its designated existing pair directory")
    if any((pair / name).exists() for name in ("reproducibility_report.json", "reproducibility_report.md")):
        raise FileExistsError("An existing B gate report must not be overwritten")
    return pair


def _file_access(api, pair, method, rep, job_dir, descriptor, runtime_hash, job_hash, check):
    expected_identity = {"dataset": descriptor["dataset"], "seed": descriptor["seed"], "line": "B", "method": method, "replicate": rep}
    if method == "paper_spec_pdpl":
        path = pair / f"{rep}_file_access_audit.json"
        sidecar = _read(path)
        check(rep + ":audit_completion_binding", sidecar["identity"] == expected_identity and sidecar["training_completed"] is True
              and sidecar["runtime_manifest_sha256"] == runtime_hash and sidecar["job_manifest_sha256"] == job_hash
              and sidecar["job_descriptor_sha256"] == file_sha256(Path(job_dir) / "job_descriptor.json")
              and sidecar["completion_sha256"] == file_sha256(pair / rep / "completion.json")
              and sidecar["hidden_truth_allowed"] is False and sidecar["test_exported"] is False)
        audit = sidecar["audit"]
    else:
        path = pair / rep / "file_access_audit.json"
        audit = _read(path)
    actual = set(audit["project_reads"])
    expected = {(Path(job_dir) / relative).resolve().relative_to(api.ROOT.resolve()).as_posix()
                for relative in input_relative_paths(method, rep)}
    check(rep + ":observed_only_file_access", audit["read_allowlist_enforced"] is True and not audit["denied_accesses"]
          and audit["test_files_read"] == 0 and {p for p in actual if "/inputs/" in p} == expected
          and not any(p.startswith("data/") or "/offline_only/" in p or "/masks/" in p for p in actual))
    return file_sha256(path)


def _report(pair, method, dataset, seed, checks, maximum, audits, error):
    result = {"status": "PASS" if checks and all(row["passed"] for row in checks) and error is None else "FAIL",
              "stage": STAGE_ID, "method": method, "dataset": dataset, "seed": seed, "line": "B",
              "replicates": list(REPLICATES), "expected_steps_per_replicate": 1000, "expected_epochs": 5,
              "execution_scope": "real_A3_GPU_gate" if method == "paper_spec_pdpl" else "real_CE_GPU_gate",
              "checks": checks, "max_abs_validation_logit_diff": maximum, "validation_only": True, "test_exported": False,
              "hidden_U_audit_performed": False, "file_access_audit_sha256": audits,
              "allowed_next_action": "STOP_ON_FAILURE_OTHERWISE_ONLY_CURRENT_AUTHORIZED_B_STAGE",
              "replicate_selection": "replicate_1_prespecified", "error": error}
    write_json(pair / "reproducibility_report.json", result)
    failures = [row["check"] for row in checks if not row["passed"]]
    with (pair / "reproducibility_report.md").open("x", encoding="utf-8") as stream:
        stream.write(f"# {method}: {dataset} / seed {seed} / protocol B\n\nStatus: **{result['status']}**.\n\n"
                     f"Two independent 1000-step / 5-epoch runs; {len(checks)} checks.\n\n"
                     f"Maximum validation logit difference: {maximum}. Failed checks: {', '.join(failures) or 'none'}.\n\n"
                     f"Error: {error or 'none'}. Validation only; hidden U truth is reserved for later offline diagnostics.\n")
    return result


def _compare(pair_dir, method, dataset, seed, runtime_hash, job_dir, job_hash):
    api = _stage_api()
    pair = _location(api, pair_dir, method, dataset, seed)
    checks, records, configs, audits = [], [], [], {}
    check = lambda name, passed: checks.append({"check": name, "passed": bool(passed)})
    maximum, error = None, None
    try:
        config, _ = api.verify_runtime(runtime_hash, sources_only=True)
        check("runtime_job_anchor", config["job_manifest_sha256"][f"{dataset}/{seed}"] == job_hash)
        for rep in REPLICATES:
            _, descriptor = api.verify_job_manifest(job_dir, job_hash, method, rep)
            check(rep + ":job_identity", (descriptor["dataset"], descriptor["seed"], descriptor["line"], descriptor["source_stage"])
                  == (dataset, seed, "B", STAGE_ID))
            inputs = load_inputs(job_dir, method, rep, descriptor)
            identity = {"dataset": dataset, "seed": seed, "line": "B", "method": method, "replicate": rep}
            # The strong A helper is method-generic; it validates the B identity
            # supplied here and never reads dataset files itself.
            record = _replicate(pair / rep, identity, config["common_config"], inputs.train, inputs.valid, check)
            records.append(record)
            run, init, sampling = record["config"], record["initialization"], record["sampling_manifest"]
            context, prov = run["context"], inputs.provenance
            check(rep + ":frozen_input_definitions", prov["common_config"] == config["common_config"] and prov["evaluation"] == config["evaluation"])
            check(rep + ":common_job_and_initialization_anchor", context["job_manifest_sha256"] == job_hash
                  and context["job_descriptor_sha256"] == file_sha256(Path(job_dir) / "job_descriptor.json")
                  and inputs.mask["mask_sha256"] == sampling["mask_sha256"] == prov["mask_sha256"] == descriptor["mask_sha256"]
                  and init["shared_path_sha256"] == prov["shared_initialization_sha256"] == descriptor["shared_initialization_sha256"]
                  and prov["source_A_evidence_seal_sha256"] == descriptor["source_A_evidence_seal_sha256"]
                  and init["optimizer_defaults"] == config["optimizer_defaults"])
            normalized = copy.deepcopy(run)
            if method == "paper_spec_pdpl":
                check(rep + ":B2_frozen_math_and_runtime", context["stage"] == STAGE_ID and context["manifest_sha256"] == runtime_hash
                      and context["runtime_manifest_sha256"] == runtime_hash and context["identity"] == {k: v for k, v in identity.items() if k != "replicate"}
                      and run["paper_spec_math"] == config["paper_spec_math"] and context["source_hashes"] == pdpl_source_hashes())
                check(rep + ":B2_observed_data_binding", context["data"] == prov and context["test_files_opened"] == 0
                      and context["hidden_truth_access"] is False and prov["hidden_truth_runtime_access"] is False
                      and context["counts"] == {k: len(inputs.mask[k]["indices"]) for k in ("R", "K", "U")}
                      and context["expected_A_shared_initialization"] == descriptor["shared_initialization_sha256"])
                check(rep + ":B2_shared_private_initialization", init["protocol"]["shared_seed"] == seed
                      and init["protocol"]["private_fake_seed"] == seed and init["protocol"]["private_rng_isolated"] is True
                      and init["protocol"]["training_rng_restored_after_construction"] is True)
                check(rep + ":B2_sampling_source_binding", sampling["source_hashes"] == context["source_hashes"]
                      and sampling["run_config_sha256"] == file_sha256(pair / rep / "run_config.json")
                      and record["completion"]["hidden_U_audit_performed"] is False)
                normalized.pop("replicate")
            else:
                independent_source = {"kind": "independent_balanced_known_labels", "seed": seed}
                check(rep + ":B1_independent_known_only", context["stage_manifest_sha256"] == runtime_hash
                      and (context["dataset"], context["seed"]) == (dataset, seed)
                      and context["sampling_source"] == sampling["source"] == independent_source
                      and context["mask_sha256"] == descriptor["mask_sha256"]
                      and context["input_train_sha256"] == prov["runtime_train_sha256"]
                      and context["input_validation_sha256"] == prov["runtime_valid_sha256"]
                      and prov["runtime_reads_U"] is False and prov["hidden_truth_runtime_access"] is False)
                check(rep + ":B1_shared_initialization", context["expected_A3_shared_initialization"] == descriptor["shared_initialization_sha256"]
                      and init["shared_seed"] == seed and init["matches_A3_shared_initialization"] is True)
                normalized.pop("identity")
            audits[rep] = _file_access(api, pair, method, rep, job_dir, descriptor, runtime_hash, job_hash, check)
            configs.append(normalized)
        check("same_config_source_environment_inputs", configs[0] == configs[1])
        maximum = _equal_pair(pair, method == "paper_spec_pdpl", records, check)
    except Exception as exc:
        error = {"type": type(exc).__name__, "message": str(exc)}
        check("gate_exception", False)
    return _report(pair, method, dataset, seed, checks, maximum, audits, error)


def compare_b2_pair(pair_dir, dataset, seed, runtime_manifest_sha256, job_dir, job_manifest_sha256):
    return _compare(pair_dir, "paper_spec_pdpl", dataset, seed, runtime_manifest_sha256, job_dir, job_manifest_sha256)


def compare_b1_pair(pair_dir, dataset, seed, runtime_manifest_sha256, job_dir, job_manifest_sha256):
    return _compare(pair_dir, "ce_known_label_balanced", dataset, seed, runtime_manifest_sha256, job_dir, job_manifest_sha256)
