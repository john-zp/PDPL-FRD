"""Byte-exact historical diagnostic functions; provenance.json records source anchors.
Only pure retrospective counting is exposed; no old experiment entrypoints.
"""
import hashlib
import json
import math


def canonical_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def epoch_diagnostics(record, truth_by_index, previous_selected):
    epoch = record["epoch"]
    ranked = record["selected_ranked_indices"]
    if (len(ranked) != len(set(ranked)) or any(type(i) is not int or i not in truth_by_index for i in ranked)
            or record["selected_count"] != len(ranked)):
        raise ValueError("Selected Q must be a unique subset of the frozen mixed U")
    selected = set(ranked)
    expected_ids = [truth_by_index[i]["sample_id"] for i in sorted(selected)]
    if record["selected_sample_ids"] != expected_ids:
        raise ValueError("Q sample IDs differ from their original row indices")
    if record["source_optimizer_steps"] != (epoch - 1) * 200 or len(selected) != (3 * epoch * len(truth_by_index)) // 50:
        raise ValueError("Mining source step or frozen floor candidate count differs")
    if record["previous_Q"] != sorted(previous_selected):
        raise ValueError("Previous-Q record disagrees with preceding epoch")
    fake = sum(truth_by_index[i]["hidden_label"] == 1 for i in selected)
    genuine = len(selected) - fake
    fake_u = sum(row["hidden_label"] == 1 for row in truth_by_index.values())
    genuine_u = len(truth_by_index) - fake_u
    reasons = {}
    def divide(numerator, denominator, name):
        if denominator == 0:
            reasons[name] = "zero_denominator"
            return None
        return numerator / denominator
    if epoch == 1:
        overlap = None
        reasons["selected_set_jaccard"] = "first_epoch_has_no_previous_selection"
    else:
        overlap = divide(len(selected & previous_selected), len(selected | previous_selected), "selected_set_jaccard")
    row = {"epoch": epoch, "source_optimizer_steps": record["source_optimizer_steps"],
        "selected_sample_ids_sha256": sha256(canonical_bytes(record["selected_sample_ids"])),
        "selected_pseudo_fake_count": len(selected), "selected_fake_count": fake, "selected_genuine_count": genuine,
        "hidden_fake_U_count": fake_u, "hidden_genuine_U_count": genuine_u,
        "pseudo_fake_precision": divide(fake, len(selected), "pseudo_fake_precision"),
        "pseudo_fake_recall": divide(fake, fake_u, "pseudo_fake_recall"),
        "genuine_contamination_rate": divide(genuine, len(selected), "genuine_contamination_rate"),
        "hidden_genuine_selection_rate": divide(genuine, genuine_u, "hidden_genuine_selection_rate"),
        "selected_set_jaccard": overlap, "selected_retained_count": len(selected & previous_selected),
        "selected_new_count": len(selected - previous_selected), "selected_dropped_count": len(previous_selected - selected),
        "zero_denominator_reasons": reasons}
    return row, selected


def round_diagnostics(record, truth, previous):
    """Only post-run counting. No inference, threshold selection, or revision."""
    j = record["round_index"]
    require(type(j) is int and 1 <= j <= 4 and record["source_optimizer_steps"] == 200*j
            and record["original_epoch"] == j+1, "Round is not aligned to frozen global step")
    indices = sorted(truth)
    require(record["U_indices"] == indices and record["U_sample_ids"] == [truth[i]["sample_id"] for i in indices],
            "Round U differs from the sealed source vault membership")
    eligible_list, ranked = record["E_indices"], record["selected_ranked_indices"]
    eligible, chosen = set(eligible_list), set(ranked)
    require(all(type(i) is int for i in eligible_list+ranked) and len(eligible) == len(eligible_list)
            and eligible_list == sorted(eligible) and len(chosen) == len(ranked)
            and chosen <= eligible <= set(indices), "Q/E must be unique ordered subsets of U")
    maximum = 3*(j+1)*len(indices)//50
    require(record["capacity"] == maximum and record["eligible_count"] == len(eligible)
            and record["selected_count"] == len(chosen) == min(maximum,len(eligible))
            and record["Q_indices"] == sorted(chosen) and record["previous_Q"] == sorted(previous),
            "Frozen global-step capacity, accepted set, or previous-Q mismatch")
    require(record["selected_sample_ids"] == [truth[i]["sample_id"] for i in sorted(chosen)]
            and record["E_sample_ids"] == [truth[i]["sample_id"] for i in eligible_list], "Selected/eligible ID mismatch")
    require(math.isfinite(record["tau"]) and 0 <= record["tau"] <= 1 and record["alpha_gate"] == .05,
            "Invalid frozen eligibility audit")
    fake_u = sum(row["hidden_label"] == 1 for row in truth.values()); genuine_u = len(truth)-fake_u
    fake = sum(truth[i]["hidden_label"] == 1 for i in chosen); genuine = len(chosen)-fake
    eligible_fake = sum(truth[i]["hidden_label"] == 1 for i in eligible); eligible_genuine=len(eligible)-eligible_fake
    reasons = {}
    def divide(n,d,name):
        if not d:reasons[name]="zero_denominator";return None
        return n/d
    if j == 1:
        overlap=None;reasons["selected_set_jaccard"]="first_round_has_no_previous_selection"
    else:overlap=divide(len(chosen&previous),len(chosen|previous),"selected_set_jaccard")
    result = {"round_index":j,"original_epoch":j+1,"source_optimizer_steps":200*j,
        "rho":[.12,.18,.24,.30][j-1],"capacity":maximum,"eligible_count":len(eligible),
        "selected_pseudo_fake_count":len(chosen),"selected_fake_count":fake,"selected_genuine_count":genuine,
        "hidden_fake_U_count":fake_u,"hidden_genuine_U_count":genuine_u,
        "pseudo_fake_precision":divide(fake,len(chosen),"pseudo_fake_precision"),
        "pseudo_fake_recall":divide(fake,fake_u,"pseudo_fake_recall"),
        "genuine_contamination_rate":divide(genuine,len(chosen),"genuine_contamination_rate"),
        "hidden_genuine_selection_rate":divide(genuine,genuine_u,"hidden_genuine_selection_rate"),
        "selected_set_jaccard":overlap,"selected_new_count":len(chosen-previous),
        "selected_dropped_count":len(previous-chosen),"selected_retained_count":len(chosen&previous),
        "capacity_fill_rate":divide(len(chosen),maximum,"capacity_fill_rate"),
        "eligible_fake_count":eligible_fake,"eligible_genuine_count":eligible_genuine,
        "eligible_precision":divide(eligible_fake,len(eligible),"eligible_precision"),
        "eligible_genuine_selection_rate":divide(eligible_genuine,genuine_u,"eligible_genuine_selection_rate"),
        "selected_sample_ids_sha256":sha256(canonical_bytes(record["selected_sample_ids"])),
        "tau":record["tau"],"R_acceptance_rate":record["R_acceptance_rate"],
        "zero_denominator_reasons":reasons}
    return result, chosen
