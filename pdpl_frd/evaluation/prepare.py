"""Explicit offline preparation of label-free final classification inputs.

Reads only a caller-hash-bound text view, local tokenizer snapshot and optional
numerical M3 artifacts. No model forward, hosted request or label input occurs.
"""
import json
from pathlib import Path
import numpy as np

from .export import sha_file, _once


def validate_text_view(value):
    if type(value) is not dict or set(value) != {'sample_ids', 'texts'}:
        raise ValueError('LABEL_FREE_IDS_AND_EXACT_TEXT_ONLY')
    ids, texts = value['sample_ids'], value['texts']
    if (type(ids) is not list or type(texts) is not list or not ids or len(ids) != len(texts)
            or len(set(ids)) != len(ids) or any(type(x) is not str for x in ids + texts)):
        raise ValueError('ALIGNED_UNIQUE_IDS_AND_STRING_TEXT_REQUIRED')
    return ids, texts


def validate_numeric_cues(value, sample_ids):
    from pdpl_frd.auxiliary.cue_cache import CUE_ORDER, _cue_array, canonical
    if type(value) is not dict or set(value) != {'sample_ids', 'cue_order', 'cues', 'cue_valid'}:
        raise ValueError('EXACT_M3_NUMERIC_ARTIFACT_FIELDS_REQUIRED')
    if value['sample_ids'] != sample_ids or value['cue_order'] != list(CUE_ORDER):
        raise ValueError('M3_ID_OR_DIMENSION_ORDER_MISMATCH')
    rows, validity = value['cues'], value['cue_valid']
    if len(rows) != len(sample_ids) or len(validity) != len(sample_ids):
        raise ValueError('M3_ROW_COUNT_MISMATCH')
    parsed = []
    for row, bit in zip(rows, validity):
        if type(bit) is not int or bit not in (0, 1) or type(row) is not list or len(row) != 6:
            raise ValueError('M3_VALIDITY_OR_ROW_SHAPE_INVALID')
        parsed.append(_cue_array(canonical(dict(zip(CUE_ORDER, row)))))
        if bit == 0 and row != [0.5] * 6:
            raise ValueError('INVALID_M3_MUST_USE_REGISTERED_PLACEHOLDER')
    return {'llm_cues': np.asarray(parsed, dtype=np.float32), 'llm_valid': np.asarray(validity, dtype=np.float32)}


def prepare_inputs(view_path, view_sha256, snapshot, output, method, auxiliary_path=None, auxiliary_sha256=None):
    if sha_file(view_path) != view_sha256:
        raise ValueError('EXACT_TEXT_VIEW_HASH_MISMATCH')
    ids, texts = validate_text_view(json.loads(Path(view_path).read_bytes()))
    root = Path(__file__).resolve().parents[2]
    from pdpl_frd.canonical_runtime import verify_model_cache
    official = json.loads((root / 'manifests/model_tokenizer_identity.json').read_bytes())
    common = json.loads((root / 'configs/protocol_a/frozen.json').read_bytes())['common_config']
    verify_model_cache(snapshot, official, common)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    tokens = tokenizer(texts, max_length=256, truncation=True, padding='max_length', return_tensors='pt')
    if set(tokens) != {'input_ids', 'attention_mask'}:
        raise ValueError('TOKENIZER_OUTPUT_FIELDS_CHANGED')
    arrays = {key: value.cpu().numpy() for key, value in tokens.items()}
    if any(a.dtype != np.int64 or a.shape != (len(ids), 256) for a in arrays.values()):
        raise ValueError('TOKENIZER_SHAPE_OR_DTYPE_CHANGED')
    if method == 'M2':
        from pdpl_frd.auxiliary.heads import build_review_signal_features
        auxiliary = {'stat_features': build_review_signal_features(texts)}
    elif method == 'M3':
        if auxiliary_path is None or auxiliary_sha256 is None or sha_file(auxiliary_path) != auxiliary_sha256:
            raise ValueError('ORIGINAL_NUMERIC_CUE_ARTIFACT_HASH_REQUIRED')
        auxiliary = validate_numeric_cues(json.loads(Path(auxiliary_path).read_bytes()), ids)
    elif method in ('ce_known_label_balanced', 'ce_replay', 'paper_spec_pdpl', 'revised_pdpl_v1'):
        auxiliary = None
    else:
        raise ValueError('UNKNOWN_CHECKPOINT_METHOD')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    _once(output / 'sample_ids.json', ids)
    np.savez(output / 'tokens.npz', **arrays)
    if auxiliary is not None:
        np.savez(output / 'auxiliary.npz', **auxiliary)
    files = {p.name: {'path': p.name, 'sha256': sha_file(p)} for p in sorted(output.iterdir()) if p.is_file()}
    _once(output / 'input_identity.json', {'files': files, 'method': method,
                                         'text_view_sha256': view_sha256,
                                         'auxiliary_source_sha256': auxiliary_sha256 if method == 'M3' else None,
                                         'labels_read': False, 'model_forward_performed': False,
                                         'input_order_preserved': True})
