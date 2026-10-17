"""No-preference source reuse is immutable; no new training/test is permitted."""
import hashlib
import json
from pathlib import Path


def verified_reuse(scope, runtime):
    scope = Path(scope).resolve()
    binding = runtime["reuse_binding"]
    if (binding["scientific_id"] != "no_preference_loss" or binding["old_source_id"] != "no_preference"
            or binding["preserve_old_run_checkpoint_threshold_test_identity"] is not True):
        raise ValueError("Expected the exact existing no-preference definition")
    path = (scope / binding["proof_path"]).resolve()
    if not path.is_relative_to(scope):
        raise ValueError("Reuse binding must be inside this new scope")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != binding["proof_sha256"]:
        raise ValueError("No-preference source binding changed")
    proof = json.loads(raw)
    if (proof["requested_method"] != "no_preference_loss" or proof["source_method"] != "no_preference"
            or len(proof["configurations"]) != 24 or len(proof["traces"]) != 48
            or proof["already_completed_test_must_not_rerun"] is not True
            or proof["frozen_common_config"] != runtime["common_config"]
            or proof["frozen_math"] != runtime["paper_spec_math"]):
        raise ValueError("No-preference recipe/coverage/once-only test identity differs")
    receipt = scope / "runtime/receipts/no_preference_cold_artifacts_verified.json"
    receipt_raw = receipt.read_bytes()
    actual_receipt_sha = hashlib.sha256(receipt_raw).hexdigest()
    expected_receipt_sha = "5d540ab3ac7a159474d485f149cebd58e0ab5212183657b9183ac19250cd42dc"
    if actual_receipt_sha != expected_receipt_sha:
        raise ValueError("Root-verified current-server cold proof changed")
    checked = json.loads(receipt_raw)
    if (checked["status"] != "PASS" or checked["checked"] != 2191 or checked["failures"]
            or len(checked["checks"]) != 2191 or len(checked["artifacts"]) != 2191
            or not all(entry["pass"] is True and entry["actual_sha256"] == entry["expected_sha256"]
                       for entry in checked["checks"])
            or sum(entry["role"] == "checkpoint" for entry in checked["checks"]) != 48):
        raise ValueError("The source's 48 checkpoints and supporting cold artifacts were not authenticated")
    return {"status": "EXACT_EXISTING_NO_PREFERENCE_REUSED", "configurations": 24,
            "training_trajectories": 48, "new_training_trajectories": 0,
            "new_test_evaluations": 0, "source_binding_sha256": binding["proof_sha256"],
            "cold_verification_receipt_sha256": actual_receipt_sha}
