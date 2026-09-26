"""Reproduce M2/M3 Protocol A with the unchanged 1000-update auxiliary engine.

Requires locally acquired/prepared inputs, local RoBERTa snapshot and, for M3,
the original first-pass cache. No hosted generation is implemented or triggered.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--method', choices=['M2', 'M3'], required=True)
    parser.add_argument('--replicate', choices=['replicate_1', 'replicate_2'], required=True)
    parser.add_argument('--cue-cache-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('OUTPUT_ALREADY_EXISTS_NO_OVERWRITE')
    if args.method == 'M3' and args.cue_cache_root is None:
        parser.error('M3 requires the original immutable Flash cache via --cue-cache-root')
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from pdpl_frd.auxiliary.heads import build_review_signal_features
    from pdpl_frd.auxiliary.engine import AuxiliaryEngine, build_model
    from pdpl_frd.canonical.public_io import load_prepared, read_prepared_manifest
    from pdpl_frd.canonical_runtime import configure, TokenizedView, environment_record, verify_model_cache
    prepared_path, prepared, manifest_sha = read_prepared_manifest(args.prepared)
    if prepared['identity']['line'] != 'A':
        raise ValueError('M2_M3_USE_PROTOCOL_A_ONLY')
    config = json.loads((ROOT / 'configs/auxiliary/training.json').read_bytes())
    dataset, seed = prepared['identity']['dataset'], prepared['identity']['seed']
    if dataset not in config['datasets'] or seed not in config['seeds']:
        raise ValueError('OUTSIDE_FROZEN_AUXILIARY_GRID')
    data = load_prepared(prepared_path, view='progressive_train')
    common = config['common_config']
    official = json.loads((ROOT / 'manifests/model_tokenizer_identity.json').read_bytes())
    verify_model_cache(args.snapshot, official, common)
    configure(seed)
    tokenizer = AutoTokenizer.from_pretrained(str(args.snapshot), local_files_only=True)
    train, valid = [TokenizedView(v, tokenizer, common['max_length']) for v in (data.train, data.valid)]
    views = {'train': data.train, 'validation': data.valid}
    if args.method == 'M2':
        features = {s: build_review_signal_features(v.texts) for s, v in views.items()}
        validity = {s: np.ones(len(v), dtype=np.float32) for s, v in views.items()}
        cache_identity = {'method': 'deterministic_statistical_features_no_LLM_cache'}
    else:
        from pdpl_frd.auxiliary.cue_cache import load_flash_cues
        cache = load_flash_cues(args.cue_cache_root)
        mapped = {s: cache.build_view(dataset, s, v.sample_ids,
                   [hashlib.sha256(t.encode('utf8')).hexdigest() for t in v.texts]) for s, v in views.items()}
        features = {s: v.cues.copy() for s, v in mapped.items()}
        validity = {s: v.cue_valid.copy() for s, v in mapped.items()}
        cache_identity = {s: v.identity for s, v in mapped.items()}
    model, initial = build_model(args.snapshot, common, seed, args.method)
    context = {'identity': {'dataset': dataset, 'seed': seed, 'method': args.method}, 'line': 'A',
               'manifest_sha256': manifest_sha, 'cache_identity': cache_identity,
               'data': data.provenance, 'environment': environment_record(),
               'tokenized_train_sha256': train.fingerprint(),
               'tokenized_validation_sha256': valid.fingerprint(),
               'validation_sample_ids': list(data.valid.sample_ids),
               'method_specification_frozen_core_parameters_jointly_trained': True,
               'public_release_reproduction': True}
    engine = AuxiliaryEngine(model, train, valid, data, common, config['paper_spec_math'],
                             args.output, args.replicate, context, args.device,
                             features=features, cue_valid=validity, initial=initial)
    engine.fit()


if __name__ == '__main__':
    main()
