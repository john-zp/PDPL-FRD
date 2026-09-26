"""Strict duplicate-run engineering gate; it never trains or selects a run."""
import json
from pathlib import Path
import numpy as np
import torch
from ..canonical_runtime import file_sha256, write_json
from ..reproducibility import state_sha256


def compare_pair(pair_dir):
    root = Path(pair_dir)
    folders = [root / "replicate_1", root / "replicate_2"]
    checks = []
    def check(name, value):
        checks.append({"check": name, "passed": bool(value)})
    completed = [json.loads((p / "completion.json").read_text()) for p in folders]
    for p, c in zip(folders, completed):
        check(p.name + ":complete_budget", c["optimizer_steps"] == 1000)
        check(p.name + ":replicate_identity", c["identity"]["replicate"] == p.name)
        for name, digest in c["artifacts"].items():
            local = Path(name)
            if local.is_absolute() or ".." in local.parts:
                raise ValueError("Unsafe artifact name")
            check(p.name + ":artifact:" + name, file_sha256(p / name) == digest)
    configs = [json.loads((p / "run_config.json").read_text()) for p in folders]
    for key in ("common", "paper_spec_math", "revised_v1"):
        check("config:" + key, configs[0].get(key) == configs[1].get(key))
    for p in folders:
        rows = [json.loads(line) for line in (p / "sampling_trajectory.jsonl").read_text().splitlines()]
        check(p.name + ":1000_ordered_steps", len(rows) == 1000 and [r["optimizer_step"] for r in rows] == list(range(1, 1001)))
        check(p.name + ":CE_masks", all(r["ce_mask"] == [t >= 0 for t in r["observed_targets"]] for r in rows))
    identity = [{k: v for k, v in c["identity"].items() if k != "replicate"} for c in completed]
    check("configuration_identity", identity[0] == identity[1])
    names = [set(c["artifacts"]) for c in completed]
    check("artifact_names", names[0] == names[1])
    max_diff = 0.
    # State records include RNG, sampler, model, optimizer and projector/Q hashes.
    for name in sorted(names[0] & names[1]):
        if name in ("initialization.json", "final_state.json", "validation_analysis.json") or name.endswith("_state.json") or name.startswith("state_step_") or name.endswith("_mining.json") or name.endswith("_gate.json"):
            values = [json.loads((p / name).read_text()) for p in folders]
            check("exact_json:" + name, values[0] == values[1])
        elif name.endswith("trajectory.jsonl"):
            check("exact_trace:" + name, file_sha256(folders[0] / name) == file_sha256(folders[1] / name))
        elif name.endswith(".npy"):
            arrays = [np.load(p / name, allow_pickle=False) for p in folders]
            check("exact_array:" + name, np.array_equal(*arrays))
            if "validation" in name and arrays[0].shape == arrays[1].shape:
                max_diff = max(max_diff, float(np.max(np.abs(arrays[0].astype(float) - arrays[1].astype(float)))))
        elif name.endswith(".pt"):
            # Only locally generated own-run checkpoints should be passed here.
            values = [torch.load(p / name, map_location="cpu", weights_only=False) for p in folders]
            check("tensor_content:" + name, state_sha256(values[0]) == state_sha256(values[1]))
    for key in ("selected_epoch", "selected_global_step", "selected_phase", "best_model_sha256", "best_projector_sha256"):
        if key in completed[0] or key in completed[1]:
            check(key, completed[0].get(key) == completed[1].get(key))
    check("max_abs_validation_logit_diff_zero", max_diff == 0.)
    report = {"status": "PASS" if all(c["passed"] for c in checks) else "FAIL",
              "identity": identity[0], "expected_steps_per_replicate": 1000,
              "max_abs_validation_logit_diff": max_diff, "checks": checks,
              "completion_sha256": {p.name: file_sha256(p / "completion.json") for p in folders},
              "result_instance": "replicate_1", "test_exported": False}
    write_json(root / "reproducibility_report.json", report)
    return report
