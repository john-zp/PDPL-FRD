"""Portable single-checkpoint export using the frozen final forward paths.

No labels, metric calculation, training, checkpoint selection, threshold search,
or provider calls. Caller supplies explicit hash-bound local artifacts. A prior
intent, including an incomplete attempt, prevents a second export to that folder.
The 2026 paper run is never invoked or modified by this module.
"""
import hashlib
import json
from pathlib import Path


def sha_file(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def _bound(root, reference):
    rel = Path(reference['path'])
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError('BOUND_ARTIFACT_PATH_MUST_BE_RELATIVE')
    path = (root / rel).resolve()
    if not path.is_relative_to(root.resolve()) or sha_file(path) != reference['sha256']:
        raise ValueError('ARTIFACT_HASH_OR_PATH_MISMATCH')
    return path


def _once(path, obj):
    with Path(path).open('x', encoding='utf8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write('\n')


def export_checkpoint(binding_path, snapshot, output, device='cuda:0'):
    """Actual frozen inference path, only called by an explicit export command."""
    import numpy as np
    import torch
    from pdpl_frd import canonical_runtime, canonical_ce_runtime, model as frozen_model, reproducibility
    from pdpl_frd.auxiliary.heads import AuxiliaryLogitHead
    from .metrics import threshold_from_binding
    root = Path(binding_path).resolve().parent
    binding = json.loads(Path(binding_path).read_bytes())
    required = {'method', 'seed', 'replicate', 'checkpoint', 'checkpoint_content_sha256',
                'model_state_sha256', 'projector_present', 'projector_content_sha256',
                'best_global_step', 'best_phase', 'validation_selected_threshold_hex',
                'selection_split', 'tokenized_inputs', 'sample_ids', 'auxiliary_inputs',
                'snapshot_files'}
    if set(binding) != required or binding['replicate'] != 'replicate_1':
        raise ValueError('EXACT_BINDING_FIELDS_AND_REPLICATE_1_REQUIRED')
    method = binding['method']
    if method not in {'ce_known_label_balanced', 'ce_replay', 'paper_spec_pdpl', 'revised_pdpl_v1', 'M2', 'M3'}:
        raise ValueError('UNKNOWN_CHECKPOINT_METHOD')
    if binding['seed'] not in (42, 2024, 2025):
        raise ValueError('SEED_OUTSIDE_REPORTED_GRID')
    threshold = threshold_from_binding(binding)
    release_root = Path(__file__).resolve().parents[2]
    official = json.loads((release_root / 'manifests/model_tokenizer_identity.json').read_bytes())
    common = json.loads((release_root / 'configs/protocol_a/frozen.json').read_bytes())['common_config']
    canonical_runtime.verify_model_cache(snapshot, official, common)
    for entry in binding['snapshot_files']:
        _bound(Path(snapshot).resolve(), entry)
    if not binding['snapshot_files']:
        raise ValueError('LOCAL_SNAPSHOT_IDENTITIES_REQUIRED')
    checkpoint_path = _bound(root, binding['checkpoint'])
    ids_path = _bound(root, binding['sample_ids'])
    token_path = _bound(root, binding['tokenized_inputs'])
    ids = json.loads(ids_path.read_bytes())
    if type(ids) is not list or not ids or len(set(ids)) != len(ids) or any(type(s) is not str for s in ids):
        raise ValueError('UNIQUE_ORDERED_SAMPLE_IDS_REQUIRED')
    with np.load(token_path, allow_pickle=False) as data:
        if set(data.files) != {'input_ids', 'attention_mask'}:
            raise ValueError('LABEL_FREE_TOKENIZED_INPUTS_REQUIRED')
        tokens = {k: data[k].copy() for k in data.files}
    if any(v.shape != (len(ids), 256) or v.dtype != np.int64 for v in tokens.values()):
        raise ValueError('FROZEN_TOKEN_SHAPE_OR_DTYPE_CHANGED')
    aux = {}
    if method in ('M2', 'M3'):
        aux_path = _bound(root, binding['auxiliary_inputs'])
        with np.load(aux_path, allow_pickle=False) as data:
            keys = {'stat_features'} if method == 'M2' else {'llm_cues', 'llm_valid'}
            if set(data.files) != keys:
                raise ValueError('AUXILIARY_INPUT_FIELDS_CHANGED')
            aux = {k: data[k].copy() for k in data.files}
    elif binding['auxiliary_inputs'] is not None:
        raise ValueError('TEXT_ONLY_METHOD_CANNOT_CONSUME_AUXILIARY_INPUT')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _once(output / 'intent.json', {'status': 'INFERENCE_INTENT_NO_RETRY',
                                 'binding_sha256': sha_file(binding_path), 'device': device})
    # Match the archived content and state identities before any model forward.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    digest = reproducibility.state_sha256
    if digest(checkpoint) != binding['checkpoint_content_sha256'] or digest(checkpoint['model']) != binding['model_state_sha256']:
        raise ValueError('CHECKPOINT_CONTENT_OR_MODEL_HASH_MISMATCH')
    projector = checkpoint.get('projector')
    if (projector is not None) != binding['projector_present']:
        raise ValueError('PROJECTOR_PRESENCE_MISMATCH')
    if binding['projector_content_sha256'] is not None and digest(projector) != binding['projector_content_sha256']:
        raise ValueError('PROJECTOR_HASH_MISMATCH')
    state = checkpoint.get('state', {})
    if checkpoint.get('global_step', state.get('optimizer_steps')) != binding['best_global_step']:
        raise ValueError('BEST_STEP_MISMATCH_NO_RESELECTION')
    if checkpoint.get('phase') is not None and checkpoint['phase'] != binding['best_phase']:
        raise ValueError('BEST_PHASE_MISMATCH')
    canonical_runtime.configure(binding['seed'])
    ce = method in {'ce_known_label_balanced', 'ce_replay'}
    if ce:
        model = canonical_ce_runtime.SharedCEModel(
            lambda: frozen_model.TransformerTextEncoder(str(snapshot), local_files_only=True),
            256, 0.1, binding['seed'])
    else:
        model = canonical_runtime.make_transformer_model(snapshot, {'hidden_dim': 256, 'dropout': 0.1}, binding['seed'])
    if method in ('M2', 'M3'):
        model.side_head = AuxiliaryLogitHead(method, binding['seed'])
    model.load_state_dict(checkpoint['model'], strict=True)
    if digest(model.state_dict()) != binding['model_state_sha256']:
        raise ValueError('RESTORED_MODEL_HASH_MISMATCH')
    model.eval(); model.requires_grad_(False); model.to(device)
    warmup = method == 'revised_pdpl_v1' and binding['best_phase'] == 'warmup'
    if (projector is None) != (ce or warmup):
        raise ValueError('CLASSIFICATION_PATH_PROJECTOR_MISMATCH')
    rows, outputs = len(ids), []
    # This dispatch is the final_test_execution_r3 forward path; no batching fusion.
    with torch.no_grad():
        for start in range(0, rows, 32):
            stop = min(start + 32, rows)
            batch = {key: torch.tensor(value[start:stop], device=device) for key, value in tokens.items()}
            if ce:
                logits = model(batch)
            elif warmup:
                base = model.encoder(**batch)
                semantic = torch.nn.functional.normalize(model.semantic_learner(base), p=2, dim=-1)
                logits = model.classifier(semantic).squeeze(-1)
            else:
                logits = model(batch, projector=projector, projection_residual=0.5)['fake_logit']
                if method in ('M2', 'M3'):
                    key = 'stat_features' if method == 'M2' else 'llm_cues'
                    cues = torch.tensor(aux[key][start:stop], dtype=torch.float32, device=device)
                    valid = (torch.ones(stop - start, dtype=torch.float32, device=device) if method == 'M2'
                             else torch.tensor(aux['llm_valid'][start:stop], dtype=torch.float32, device=device))
                    logits = model.side_head.augment(logits, cues, valid)
            if logits.dtype != torch.float32 or tuple(logits.shape) != (stop - start,):
                raise ValueError('LOGIT_DTYPE_OR_SHAPE')
            outputs.append(logits.detach().cpu().numpy())
    logits = np.concatenate(outputs)
    if not np.isfinite(logits).all():
        raise ValueError('NONFINITE_PREDICTIONS')
    scores = np.exp(-np.logaddexp(0.0, -np.asarray(logits, dtype=np.float64)))
    _once(output / 'sample_ids.json', ids)
    for name, array in [('raw_logits', logits), ('probabilities', scores),
                        ('predictions_fixed_0_5', (scores >= 0.5).astype(np.uint8)),
                        ('predictions_validation_selected', (scores >= threshold).astype(np.uint8))]:
        with (output / (name + '.npy')).open('xb') as stream:
            np.save(stream, array, allow_pickle=False)
    files = {p.name: sha_file(p) for p in sorted(output.iterdir()) if p.is_file()}
    _once(output / 'completion.json', {'status': 'PREDICTION_EXPORT_COMPLETE', 'files': files,
                                     'binding_sha256': sha_file(binding_path), 'labels_loaded': False,
                                     'metrics_computed': False, 'checkpoint_reselected': False,
                                     'threshold_reselected': False, 'rows': rows})
