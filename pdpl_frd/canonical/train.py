"""Public training adapter around unchanged, previously executed engines.

This module packages future reproduction commands. Release checks do not call
run(): they use synthetic CPU fixtures, never paper models or review data.
"""
import argparse
import json
from pathlib import Path

from .public_io import load_prepared, read_prepared_manifest
from ..canonical_runtime import (TokenizedView, configure, environment_record,
    file_sha256, make_transformer_model, verify_model_cache, write_json)
from ..canonical_ce_runtime import SharedCEModel
from ..model import TransformerTextEncoder
from ..reproducibility import state_sha256, rng_state_snapshot

ROOT = Path(__file__).resolve().parents[2]
METHODS = {"A": {"a1": "ce_known_label_balanced", "a2": "ce_replay", "a3": "paper_spec_pdpl"},
           "B": {"b1": "ce_known_label_balanced", "b2": "paper_spec_pdpl", "revised_v1": "revised_pdpl_v1"}}


def source_hashes():
    return {str(p.relative_to(ROOT)).replace("\\", "/"): file_sha256(p)
            for p in sorted((ROOT / "pdpl_frd").rglob("*.py"))}


def config_for(line, revised=False):
    path = ROOT / "configs" / ("revised_v1" if revised else "protocol_" + line.lower()) / "frozen.json"
    config = json.loads(path.read_text())
    registry = json.loads((ROOT / "manifests/protocol_registry.json").read_text())
    for key in ("common_config", "paper_spec_math", "evaluation"):
        expected = registry[key]
        if revised and key == "common_config":
            expected = {**expected, "supervised_warmup_steps": 200}
        if config[key] != expected:
            raise ValueError("Configuration differs from the published method registry: " + key)
    if (config["common_config"]["total_optimizer_steps"], config["common_config"]["epochs"],
            config["common_config"]["optimizer_steps_per_epoch"]) != (1000, 5, 200):
        raise ValueError("Published optimizer budget changed")
    return config


def replay_from_disk(source, gate_path, data, replicate):
    source, gate_path = Path(source).resolve(), Path(gate_path).resolve()
    if source.name != replicate or gate_path.parent != source.parent:
        raise ValueError("Replay must use the corresponding replicate and its pair-level gate")
    gate = json.loads(gate_path.read_text())
    if gate.get("status") != "PASS" or gate.get("max_abs_validation_logit_diff") != 0:
        raise ValueError("A3 pair must pass exact determinism before A2 replay")
    manifest = json.loads((source / "sampling_manifest.json").read_text())
    expected = {"dataset": data.mask["dataset"], "seed": data.mask["seed"], "line": "A",
                "method": "paper_spec_pdpl", "replicate": replicate}
    if manifest["identity"] != expected or manifest.get("sealed") is not True or manifest["optimizer_steps"] != 1000:
        raise ValueError("A3 replay identity mismatch")
    for name, key in (("sampling_trajectory.jsonl", "sampling_trajectory_sha256"),
                      ("run_config.json", "run_config_sha256")):
        if file_sha256(source / name) != manifest[key]:
            raise ValueError("On-disk replay/config content changed")
    if manifest["mask_sha256"] != data.mask["mask_sha256"]:
        raise ValueError("Replay mask mismatch")
    rows = [json.loads(line) for line in (source / "sampling_trajectory.jsonl").read_text().splitlines()]
    if len(rows) != 1000:
        raise ValueError("Incomplete replay trajectory")
    positions = {sid: i for i, sid in enumerate(data.train.sample_ids)}
    for step, row in enumerate(rows, 1):
        if row["optimizer_step"] != step or row["epoch"] != (step - 1) // 200 + 1 or row["epoch_step"] != (step - 1) % 200 + 1:
            raise ValueError("Out-of-order replay step")
        labels = [data.train.observed_labels[positions[sid]] for sid in row["input_sample_ids"]]
        if len(labels) != 32 or row["observed_targets"] != labels or row["ce_mask"] != [x >= 0 for x in labels]:
            raise ValueError("Replay labels/CE mask mismatch")
    data.source_trace = rows
    return {"kind": "replicate_bound_sealed_A3_trajectory", "trajectory_sha256": manifest["sampling_trajectory_sha256"],
            "replicate": replicate, "gate_sha256": file_sha256(gate_path),
            "sampling_manifest_sha256": file_sha256(source / "sampling_manifest.json")}


def run(args, line):
    # No test path or hidden-label source is in this interface.
    _, prepared, _ = read_prepared_manifest(args.inputs)
    identity = prepared["identity"]
    if identity["line"] != line:
        raise ValueError("CLI protocol and prepared mask differ")
    method = METHODS[line][args.method]
    revised = method == "revised_pdpl_v1"
    ce = method in ("ce_known_label_balanced", "ce_replay")
    known_only = revised or method == "ce_known_label_balanced"
    data = load_prepared(args.inputs, "known_train" if known_only else "progressive_train")
    config = config_for(line, revised)
    common = config["common_config"]
    if Path(args.output).exists():
        raise ValueError("Output already exists; never overwrite a completed or failed run")
    configure(identity["seed"])
    official = json.loads((ROOT / "manifests/model_tokenizer_identity.json").read_text())
    cache = verify_model_cache(args.snapshot, official, common)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.snapshot), local_files_only=True)
    train, valid = (TokenizedView(v, tokenizer, common["max_length"]) for v in (data.train, data.valid))
    if ce:
        model = SharedCEModel(lambda: TransformerTextEncoder(str(args.snapshot), local_files_only=True),
                              common["hidden_dim"], common["dropout"], identity["seed"])
    else:
        model = make_transformer_model(args.snapshot, common, identity["seed"])
    initializations = json.loads((ROOT / "manifests/initialization_identity.json").read_text())["entries"]
    expected_init = next(row for row in initializations if row["seed"] == identity["seed"])
    actual_init = model.initialization_hashes()
    if actual_init["shared_path_sha256"] != expected_init["shared_path_sha256"]:
        raise ValueError("Shared initialization differs from frozen model/runtime identity")
    if not ce and actual_init["private_pdpl_sha256"] != expected_init["private_pdpl_sha256"]:
        raise ValueError("Private PDPL initialization differs from frozen identity")
    context = {**identity, "source_hashes": source_hashes(), "environment": environment_record(),
               "data": data.provenance, "model_cache": cache,
               "execution_scope": "public_reproduction", "tokenized_train_sha256": train.fingerprint(),
               "tokenized_validation_sha256": valid.fingerprint(),
               "validation_sample_ids": list(data.valid.sample_ids),
               "validation_labels_sha256": state_sha256(valid.labels)}
    if ce:
        data.provenance["shared_initialization_sha256"] = expected_init["shared_path_sha256"]
        data.provenance["optimizer_defaults"] = expected_init["optimizer_defaults"]
        if method == "ce_replay":
            if not args.replay_source or not args.replay_gate:
                raise ValueError("A2 requires --replay-source and --replay-gate; generation is forbidden")
            context["sampling_source"] = replay_from_disk(args.replay_source, args.replay_gate, data, args.replicate)
            init = json.loads((Path(args.replay_source) / "initialization.json").read_text())
            if init["shared_path_sha256"] != data.provenance["shared_initialization_sha256"]:
                raise ValueError("CE shared initialization does not match paired A3")
        else:
            if args.replay_source or args.replay_gate:
                raise ValueError("Independent CE must not read an A3 trajectory")
            context["sampling_source"] = {"kind": "independent_balanced_known_labels", "seed": identity["seed"]}
        if line == "A":
            from ..canonical_a_ce import CEEngine
        else:
            from ..canonical_b_ce import CEEngine
        engine = CEEngine(model, train, valid, data, common, method, args.replicate, args.output, context, args.device)
    elif revised:
        from ..revised_v1_grid_runner import RevisedEngine
        config = {**config, "identity": {**identity, "method": method}}
        def progressive_loader(engine, state):
            if engine.global_step != 200:
                raise ValueError("U must not be opened before the 200-step warm-up boundary")
            before = state_sha256(rng_state_snapshot())
            loaded = load_prepared(args.inputs, "progressive_train")
            tokens = TokenizedView(loaded.train, tokenizer, common["max_length"])
            if state_sha256(rng_state_snapshot()) != before:
                raise ValueError("Input transition changed RNG state")
            receipt = {"source_global_step": 200, "before_state": state,
                       "input_manifest_sha256": loaded.provenance["prepared_manifest_sha256"],
                       "tokenized_progressive_sha256": tokens.fingerprint(), "hidden_truth_access": False}
            write_json(engine.output / "progressive_input_transition.json", receipt)
            return loaded, tokens, receipt
        engine = RevisedEngine(model, train, valid, data, config, args.output, args.replicate,
                               context, args.device, progressive_loader, None)
    else:
        if line == "A":
            from ..canonical_a_a3 import PaperSpecEngine
        else:
            from ..canonical_b_pdpl import PaperSpecEngine
        engine = PaperSpecEngine(model, train, valid, data, common, config["paper_spec_math"],
                                 args.output, args.replicate, context, args.device)
    # Library optimizer defaults are part of the original execution identity.
    if json.loads(json.dumps(engine.optimizer.defaults)) != expected_init["optimizer_defaults"]:
        raise ValueError("Optimizer defaults differ; use the recorded training runtime")
    engine.fit()


def main(line):
    parser = argparse.ArgumentParser(description="Reproduce one published protocol " + line + " run; no test export")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True, help="Verified local backbone snapshot directory; no download")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=METHODS[line], required=True)
    parser.add_argument("--replicate", choices=("replicate_1", "replicate_2"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--replay-source", type=Path)
    parser.add_argument("--replay-gate", type=Path)
    args = parser.parse_args()
    run(args, line)
