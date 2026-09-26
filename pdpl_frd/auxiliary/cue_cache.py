"""Read-only Flash cue binding and engineering preflight; no labels or metrics.

Only cue JSON numbers are interpreted. Zero-shot and raw provider responses are
hashed but never parsed for scores. Research text is neither read nor exported.
"""
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import uuid

import numpy as np

MODEL = 'deepseek-flash'
STATUS = 'FORMAL_FLASH_LLM_EVIDENCE_GENERATED_STOPPED'
CUE_ORDER = ('deception_likelihood', 'genericness', 'experiential_specificity',
             'promotional_tone', 'template_repetition', 'internal_inconsistency')
ROLE_HASHES = {
    'cue': ('f669fee95231b69b6ba8adfd2abd151cd1b36b2d720b507b17787f16e594b9a0',
            'd82c19bc434d1a4ff3e08882fb3eedfe11b59e24fa3605df91fbce9cd3766ff9'),
    'zero_shot': ('0064fb9ef941c2747e46e3fb21c093492fee14250ddc36850e1b3f43c06f603d',
                  '14f76a2974e6c32df6822734532b5344b0e617da8b6217f404a5af6e0cb7efe6')}
DATASETS = {'amazon': 'amazon', 'amazon_cg_or': 'amazon', 'bfrd': 'bfrd', 'bfrd_bengali': 'bfrd'}
NAMESPACES = {'amazon': 'amazon_cg_or', 'bfrd': 'bfrd_bengali'}
SPLITS = {'train': 'train', 'valid': 'valid', 'validation': 'valid'}
MANIFEST_REL = 'controlled/formal_generation_request_manifest_flash_r1.json'
INDEX_REL = 'final/formal_llm_cache_index_final.json'
FINAL_MANIFEST_REL = 'final/formal_llm_generation_final_manifest.json'
COMPLETION_REL = 'final/formal_llm_generation_completion_receipt.json'
FAILURE_REL = 'final/formal_llm_failure_inventory_final.json'
IDENTITY_REL = 'final/formal_llm_model_identity_evidence.json'
FINAL_FILES = {'formal_llm_cache_index_final.json', 'formal_llm_failure_inventory_final.json',
    'formal_llm_generation_completion_receipt.json', 'formal_llm_generation_final_manifest.json',
    'formal_llm_generation_final_report.md', 'formal_llm_leakage_audit_final.json',
    'formal_llm_model_identity_evidence.json', 'formal_llm_usage_and_cost_final.json'}
FROZEN_BINDINGS = {
    'manifest_sha256': '86e57adf954dcd49a7a7d5c3e9fc240cb03ecc92bf6518d6f30f859a4d8f2253',
    'cache_index_sha256': 'd03fb26508a2268613564610e21e9092018a55aad4026aac17aac4b56cbddd48',
    'final_cache_seal_sha256': 'c85f0c329cdb86edcd1d0da14f7ccb9fb227e7897be9a7003fa5bb79ca2ec518',
    'final_package_seal_sha256': '3eb168d44438714e386049fc5f4a9df2b0ce451e8b02d6094524b0ea4cb5b7a3',
    'effective_config_sha256': '91daeb8822162cbe1033a8616bf7f767e2c0f2abf8ad1c729d8469f0851bd12b',
    'planned_keys': 49433, 'role_counts': {'cue': 44488, 'zero_shot': 4945},
    'dataset_split_counts': {'amazon/train': 32318, 'amazon/valid': 4043, 'bfrd/train': 7225, 'bfrd/valid': 902},
    'expected_missing_provider': [{'manifest_ordinal': 24915,
        'cache_key': '32a4839d414c1c5e7359f70ebcb1be3fbbf885f42237f0d9f3a5d464e81e4504',
        'role': 'cue',
        'failure_placeholder_sha256': 'fc6d93f49118a67f9c000c384b42d4cdb829a62efbf0f780e8f3b36f2014cf4c',
        'resolution_sha256': '3d652f07ce4f55bd84e34d0ccaead5db12b86e7b937919985899e10a43c7e3ec'}]}


class CueCacheError(Exception):
    """Fixed engineering error codes; no review text or cue values in messages."""


def require(value, code):
    if not value:
        raise CueCacheError(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def valid_sha(value):
    return type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'DUPLICATE_JSON_KEY')
        result[key] = value
    return result


def _constant(_value):
    raise CueCacheError('NONFINITE_JSON_NUMBER')


def _json(blob, decimal_numbers=False):
    try:
        kwargs = {'parse_float': Decimal, 'parse_int': Decimal} if decimal_numbers else {}
        return json.loads(blob, object_pairs_hook=_pairs, parse_constant=_constant, **kwargs)
    except (ValueError, UnicodeError, TypeError):
        raise CueCacheError('INVALID_JSON_ARTIFACT') from None


def _safe(root, rel):
    require(type(rel) is str and rel and '\\' not in rel and ':' not in rel,
            'UNSAFE_ARTIFACT_PATH')
    parts = PurePosixPath(rel).parts
    require(not PurePosixPath(rel).is_absolute() and all(p not in ('', '.', '..') for p in parts),
            'UNSAFE_ARTIFACT_PATH')
    require(not any(re.search(r'(^|[_.-])test(?:ing)?($|[_.-])', p, re.I) for p in parts),
            'TEST_ARTIFACT_FORBIDDEN')
    current = root
    for part in parts:
        current = current / part
        require(not current.is_symlink(), 'SYMLINK_ARTIFACT_FORBIDDEN')
    require(current.resolve().is_relative_to(root.resolve()), 'ARTIFACT_ESCAPES_CACHE_ROOT')
    return current


def _read(root, rel, expected_sha):
    require(valid_sha(expected_sha), 'EXPECTED_ARTIFACT_SHA_REQUIRED')
    path = _safe(root, rel)
    require(path.is_file(), 'SEALED_ARTIFACT_MISSING')
    blob = path.read_bytes()
    require(sha(blob) == expected_sha, 'SEALED_ARTIFACT_SHA_MISMATCH')
    return blob


def _seal(root, relative, expected_sha):
    try:
        lines = _read(root, relative, expected_sha).decode('ascii').splitlines()
    except UnicodeError:
        raise CueCacheError('INVALID_SEAL_ENCODING') from None
    result = {}
    for line in lines:
        items = line.split('  ', 1)
        require(len(items) == 2 and valid_sha(items[0]) and items[1] not in result,
                'INVALID_OR_DUPLICATE_SEAL_ENTRY')
        _safe(root, str(PurePosixPath(relative).parent / items[1]))
        result[items[1]] = items[0]
    return result


def _scope(dataset, split):
    require(dataset in DATASETS and split in SPLITS, 'FORBIDDEN_DATASET_OR_SPLIT')
    return DATASETS[dataset], SPLITS[split]


def _sample(sample, text_sha, role):
    require(type(sample) is dict and set(sample) == {'sample_id', 'dataset', 'split'},
            'SAMPLE_MAPPING_FIELDS_CHANGED')
    dataset, split = _scope(sample['dataset'], sample['split'])
    require(sample['dataset'] in ('amazon', 'bfrd') and sample['split'] in ('train', 'valid'),
            'MANIFEST_SCOPE_ALIAS_CHANGED')
    require(role == 'cue' or split == 'valid', 'TRAIN_ZERO_SHOT_FORBIDDEN')
    sample_id = sample['sample_id']
    match = re.fullmatch(r'([^:]+):(train|valid):([1-9][0-9]*):([0-9a-f]{20})', sample_id) if type(sample_id) is str else None
    require(match is not None and match[1] == NAMESPACES[dataset] and match[2] == split and
            match[4] == text_sha[:20], 'SAMPLE_ID_TEXT_OR_SPLIT_MISMATCH')
    return dataset, split, sample_id


def _cue_array(blob):
    obj = _json(blob, decimal_numbers=True)
    require(type(obj) is dict and set(obj) == set(CUE_ORDER), 'CUE_SCHEMA_KEYS_CHANGED')
    values = []
    for name in CUE_ORDER:
        value = obj[name]
        require(type(value) is Decimal and value.is_finite() and Decimal(0) <= value <= Decimal(1),
                'CUE_NONNUMERIC_OR_OUT_OF_RANGE')
        values.append(float(value))
    array = np.asarray(values, dtype='<f4')
    require(array.shape == (6,) and np.isfinite(array).all(), 'CUE_FLOAT32_CONVERSION_FAILED')
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class CueView:
    sample_ids: tuple
    text_sha256s: tuple
    cues: np.ndarray
    cue_valid: np.ndarray
    identity: dict


class CueCache:
    def __init__(self, mappings, report, bindings):
        self._mappings = mappings
        self._report = report
        self._bindings = dict(bindings)

    def get(self, dataset, split, sample_id, text_sha256):
        dataset, split = _scope(dataset, split)
        require(valid_sha(text_sha256), 'TEXT_SHA_REQUIRED')
        identity = (dataset, split, sample_id)
        require(identity in self._mappings, 'CUE_SAMPLE_MAPPING_MISSING')
        item = self._mappings[identity]
        require(item['text_sha256'] == text_sha256, 'CUE_SAMPLE_TEXT_SHA_MISMATCH')
        return item['vector'].copy(), item['cue_valid']

    def build_view(self, dataset, split, sample_ids, text_sha256s):
        dataset, split = _scope(dataset, split)
        ids, hashes = tuple(sample_ids), tuple(text_sha256s)
        require(len(ids) == len(hashes) and len(set(ids)) == len(ids), 'VIEW_ORDER_OR_DUPLICATE_IDS')
        require(len(ids) == self._report['dataset_split_counts'][dataset + '/' + split],
                'VIEW_MUST_COVER_COMPLETE_FROZEN_SPLIT')
        expected = {key[2] for key in self._mappings if key[:2] == (dataset, split)}
        require(set(ids) == expected, 'VIEW_SAMPLE_SET_MISMATCH')
        cues = np.empty((len(ids), 6), dtype='<f4')
        valid = np.empty((len(ids),), dtype='<f4')
        for i, (sample_id, text_sha) in enumerate(zip(ids, hashes)):
            vector, bit = self.get(dataset, split, sample_id, text_sha)
            cues[i], valid[i] = vector, bit
        identity = {'dataset': dataset, 'split': split, 'row_count': len(ids), 'cue_dimension': 6,
            'cue_order': list(CUE_ORDER), 'dtype': 'float32', 'byte_order': 'little',
            'conversion_rule': 'strict decimal numeric validation -> Python float -> numpy little-endian float32; no normalization/clipping',
            'ordered_sample_ids_sha256': sha(canonical(ids)),
            'ordered_text_sha256s_sha256': sha(canonical(hashes)),
            'cue_matrix_float32_sha256': sha(cues.tobytes(order='C')),
            'cue_valid_float32_sha256': sha(valid.tobytes(order='C')),
            'invalid_cue_count': int(np.count_nonzero(valid == 0)),
            'manifest_sha256': self._bindings['manifest_sha256'],
            'cache_index_sha256': self._bindings['cache_index_sha256'],
            'final_cache_seal_sha256': self._bindings['final_cache_seal_sha256'],
            'final_package_seal_sha256': self._bindings['final_package_seal_sha256'],
            'requested_model': MODEL, 'zero_shot_scores_loaded': False,
            'labels_or_predictions_read': False, 'test_access': False}
        cues.setflags(write=False)
        valid.setflags(write=False)
        return CueView(ids, hashes, cues, valid, identity)

    def engineering_report(self):
        return json.loads(canonical(self._report))


def load_flash_cues(cache_root, expected_bindings=None):
    """Verify a sealed cache, then map exact local identities to fixed float32 cues.

Production callers omit expected_bindings to use the accepted immutable hashes.
The explicit argument supports equivalent server paths and synthetic fixtures;
it must itself be bound by the caller's frozen training manifest.
"""
    root = Path(cache_root).absolute()
    require(root.is_dir() and not root.is_symlink() and root.resolve() == root, 'INVALID_CACHE_ROOT')
    b = dict(FROZEN_BINDINGS if expected_bindings is None else expected_bindings)
    require(set(b) == set(FROZEN_BINDINGS), 'INCOMPLETE_CACHE_IDENTITY_BINDINGS')
    for name in ('manifest_sha256', 'cache_index_sha256', 'final_cache_seal_sha256',
                 'final_package_seal_sha256', 'effective_config_sha256'):
        require(valid_sha(b[name]), 'INVALID_CACHE_IDENTITY_HASH')
    require(type(b['planned_keys']) is int and sum(b['role_counts'].values()) == b['planned_keys'] and
            set(b['role_counts']) == set(ROLE_HASHES), 'INVALID_EXPECTED_SCOPE')
    final_entries = _seal(root, 'final/SHA256SUMS', b['final_package_seal_sha256'])
    require(set(final_entries) == FINAL_FILES, 'FINAL_PACKAGE_SCOPE_CHANGED')
    final_blobs = {name: _read(root, 'final/' + name, digest) for name, digest in final_entries.items()}
    require(sha(final_blobs[PurePosixPath(INDEX_REL).name]) == b['cache_index_sha256'], 'CACHE_INDEX_IDENTITY_CHANGED')
    final_manifest = _json(final_blobs[PurePosixPath(FINAL_MANIFEST_REL).name])
    completion = _json(final_blobs[PurePosixPath(COMPLETION_REL).name])
    index = _json(final_blobs[PurePosixPath(INDEX_REL).name])
    failures = _json(final_blobs[PurePosixPath(FAILURE_REL).name])
    model_identity = _json(final_blobs[PurePosixPath(IDENTITY_REL).name])
    for meta in (final_manifest, completion):
        require(meta.get('status') == STATUS and meta.get('formal_generator') == MODEL and
                meta.get('manifest_sha256') == b['manifest_sha256'] and
                meta.get('final_cache_seal_sha256') == b['final_cache_seal_sha256'] and
                meta.get('pro_pilot_formal_use') == 'PERMANENTLY_FORBIDDEN', 'FINAL_GENERATOR_IDENTITY_CHANGED')
    require(final_manifest.get('cache_index_sha256') == b['cache_index_sha256'] and
            completion.get('planned_keys') == completion.get('terminal_keys') == b['planned_keys'] and
            completion.get('pending') == 0 and completion.get('test_accesses') == 0 and
            completion.get('performance_analysis_performed') is False, 'GENERATION_NOT_FROZEN_COMPLETE')
    require(model_identity.get('provider') == 'DeepSeek' and model_identity.get('requested_model') == MODEL and
            model_identity.get('api_returned_models') == [MODEL] and
            model_identity.get('immutable_provider_snapshot_guarantee') == 'NOT AVAILABLE' and
            model_identity.get('reproducibility_object') == 'SEALED FIRST-PASS RESPONSE CACHE',
            'MODEL_EVIDENCE_CHANGED')
    manifest = _json(_read(root, MANIFEST_REL, b['manifest_sha256']))
    require(manifest.get('bindings', {}).get('model') == MODEL and
            manifest.get('bindings', {}).get('effective_config_sha256') == b['effective_config_sha256'],
            'MANIFEST_GENERATOR_CHANGED')
    requests = manifest.get('requests')
    require(type(requests) is list and type(index) is list and len(requests) == len(index) == b['planned_keys'],
            'REQUEST_OR_INDEX_SCOPE_CHANGED')
    require(Counter(r.get('role') for r in requests) == b['role_counts'], 'ROLE_COUNTS_CHANGED')
    keys, all_samples, cue_samples = set(), set(), set()
    scope_counts = Counter()
    for request in requests:
        role = request['role']
        require(request.get('status') == 'PENDING' and request.get('model') == MODEL and
                request.get('effective_config_sha256') == b['effective_config_sha256'] and
                (request.get('prompt_sha256'), request.get('schema_sha256')) == ROLE_HASHES[role],
                'REQUEST_FROZEN_CONFIG_CHANGED')
        require(valid_sha(request.get('text_sha256')) and valid_sha(request.get('request_payload_sha256')),
                'REQUEST_HASH_INVALID')
        key = sha(canonical([request['text_sha256'], role, MODEL, *ROLE_HASHES[role], b['effective_config_sha256']]))
        require(request.get('request_key') == key and key not in keys, 'REQUEST_KEY_CHANGED_OR_DUPLICATE')
        keys.add(key)
        require(type(request.get('local_samples')) is list and request['local_samples'], 'MISSING_LOCAL_MAPPING')
        for sample in request['local_samples']:
            identity = _sample(sample, request['text_sha256'], role)
            require((role, *identity) not in all_samples, 'DUPLICATE_SAMPLE_ROLE_MAPPING')
            all_samples.add((role, *identity))
            if role == 'cue':
                cue_samples.add(identity)
                scope_counts[identity[0] + '/' + identity[1]] += 1
    require(dict(scope_counts) == b['dataset_split_counts'], 'FROZEN_SPLIT_COUNTS_CHANGED')
    require(final_manifest.get('ordered_keys_sha256') == sha(canonical([r['request_key'] for r in requests])),
            'ORDERED_REQUEST_IDENTITY_CHANGED')
    # All split/model/identity checks precede access to controlled request files.
    cache_entries = _seal(root, 'controlled/requests/SHA256SUMS', b['final_cache_seal_sha256'])
    base = _safe(root, 'controlled/requests')
    folders = {f'{i:06d}_{r["request_key"]}' for i, r in enumerate(requests, 1)}
    actual = {p.name for p in base.iterdir()}
    require(actual == folders | {'SHA256SUMS'}, 'REQUEST_DIRECTORY_SCOPE_CHANGED')
    expected_missing = {item['manifest_ordinal']: item for item in b['expected_missing_provider']}
    require(len(expected_missing) == len(b['expected_missing_provider']), 'DUPLICATE_FAILURE_BINDING')
    expected_seal_paths, seen_ids, seen_clients = set(), set(), set()
    mappings, outcomes, missing = {}, Counter(), []
    for ordinal, (request, idx) in enumerate(zip(requests, index), 1):
        folder = f'{ordinal:06d}_{request["request_key"]}'
        require(type(idx) is dict and idx.get('manifest_ordinal') == ordinal and
                idx.get('cache_key') == request['request_key'] and idx.get('role') == request['role'] and
                idx.get('local_sample_mapping') == request['local_samples'] and
                idx.get('request_canonical_sha256') == request['request_payload_sha256'],
                'INDEX_REQUEST_MAPPING_MISMATCH')
        def artifact(name):
            rel = folder + '/' + name
            require(rel in cache_entries, 'REQUEST_ARTIFACT_NOT_SEALED')
            expected_seal_paths.add(rel)
            return _read(root, 'controlled/requests/' + rel, cache_entries[rel])
        intent_blob, receipt_blob = artifact('intent.json'), artifact('receipt.json')
        intent, receipt = _json(intent_blob), _json(receipt_blob)
        for obj in (intent, receipt):
            for name, value in {'manifest_ordinal': ordinal, 'cache_key': request['request_key'],
                'manifest_sha256': b['manifest_sha256'], 'request_canonical_sha256': request['request_payload_sha256'],
                'role': request['role'], 'local_sample_mapping': request['local_samples'],
                'effective_config_sha256': b['effective_config_sha256'], 'retry_count': 0}.items():
                require(type(obj.get(name)) is type(value) and obj[name] == value, 'INTENT_OR_RECEIPT_BINDING_CHANGED')
        require(receipt.get('intent_sha256') == sha(intent_blob), 'INTENT_SHA_CHANGED')
        client_id = receipt.get('client_request_id')
        try:
            is_uuid = type(client_id) is str and str(uuid.UUID(client_id)) == client_id
        except (ValueError, AttributeError, TypeError):
            is_uuid = False
        require(is_uuid and intent.get('client_request_id') == client_id and client_id not in seen_clients,
                'CLIENT_REQUEST_ID_CHANGED_OR_DUPLICATE')
        seen_clients.add(client_id)
        files = {p.name for p in _safe(root, 'controlled/requests/' + folder).iterdir()}
        if ordinal not in expected_missing:
            require(files == {'intent.json', 'receipt.json', 'raw_response.bin', 'parsed_output.json'},
                    'VALID_RESPONSE_ARTIFACT_SCOPE_CHANGED')
            require(idx.get('outcome') == receipt.get('outcome') == 'COMPLETED_VALID' and
                    idx.get('operational_status') == receipt.get('operational_status') == 'COMPLETED' and
                    receipt.get('queue_stop') is False and receipt.get('http_status') == 200 and
                    receipt.get('response_status') == 'completed' and receipt.get('returned_model') == MODEL and
                    receipt.get('schema_validation_status') == 'VALID' and
                    idx.get('provider_output_missing') is False and idx.get('placeholder_used') is False,
                    'COMPLETED_PROVIDER_IDENTITY_CHANGED')
            response_id = receipt.get('response_id')
            require(type(response_id) is str and response_id and response_id == idx.get('response_id') and
                    response_id not in seen_ids, 'RESPONSE_ID_MISSING_CHANGED_OR_DUPLICATE')
            seen_ids.add(response_id)
            raw, parsed = artifact('raw_response.bin'), artifact('parsed_output.json')
            require(sha(raw) == idx.get('response_raw_sha256') == receipt.get('response_raw_sha256') and
                    sha(parsed) == idx.get('parsed_output_sha256') == receipt.get('parsed_output_sha256'),
                    'PROVIDER_RESPONSE_HASH_CHANGED')
            vector, cue_valid = (_cue_array(parsed), 1) if request['role'] == 'cue' else (None, None)
        else:
            frozen_failure = expected_missing[ordinal]
            require(request['role'] == frozen_failure['role'] == 'cue' and
                    request['request_key'] == frozen_failure['cache_key'], 'UNEXPECTED_TERMINAL_FAILURE')
            require(files == {'intent.json', 'receipt.json', 'resolution.json', 'failure_placeholder.json'},
                    'FAILURE_ARTIFACT_SCOPE_CHANGED')
            require(receipt.get('outcome') == 'TERMINAL_FAILURE_UNCERTAIN_TRANSPORT' and
                    receipt.get('operational_status') == idx.get('operational_status') == 'TERMINAL_FAILURE' and
                    receipt.get('queue_stop') is True and receipt.get('failure_code') == 'TRANSPORT_OUTCOME_UNKNOWN_TimeoutError' and
                    idx.get('outcome') == 'TERMINAL_UNCERTAIN_TRANSPORT_FAILURE' and
                    idx.get('provider_output_missing') is True and idx.get('placeholder_used') is True,
                    'FAILURE_STATUS_CHANGED')
            require(all(receipt.get(name) is None for name in ('response_id', 'returned_model', 'http_status',
                    'response_status', 'response_raw_sha256', 'parsed_output_sha256')) and
                    all(idx.get(name) is None for name in ('response_id', 'response_raw_sha256', 'parsed_output_sha256')),
                    'PLACEHOLDER_MASQUERADES_AS_PROVIDER_OUTPUT')
            resolution_blob, placeholder_blob = artifact('resolution.json'), artifact('failure_placeholder.json')
            require(sha(resolution_blob) == idx.get('resolution_sha256') == frozen_failure['resolution_sha256'] and
                    sha(placeholder_blob) == idx.get('failure_placeholder_sha256') == frozen_failure['failure_placeholder_sha256'] and
                    sha(receipt_blob) == idx.get('original_receipt_sha256'), 'FAILURE_EVIDENCE_HASH_CHANGED')
            resolution, placeholder = _json(resolution_blob), _json(placeholder_blob)
            require(resolution.get('original_receipt_sha256') == sha(receipt_blob) and
                    resolution.get('original_intent_sha256') == sha(intent_blob) and
                    resolution.get('client_request_id') == client_id and resolution.get('queue_stop') is False and
                    resolution.get('no_second_formal_generation') is True and resolution.get('retry_count') == 0 and
                    resolution.get('failure_placeholder_sha256') == sha(placeholder_blob) and
                    resolution.get('manifest_ordinal') == ordinal and resolution.get('cache_key') == request['request_key'] and
                    resolution.get('manifest_sha256') == b['manifest_sha256'] and
                    resolution.get('request_canonical_sha256') == request['request_payload_sha256'] and
                    resolution.get('requested_model') == MODEL and resolution.get('role') == 'cue' and
                    resolution.get('outcome') == 'TERMINAL_UNCERTAIN_TRANSPORT_FAILURE' and
                    resolution.get('provider_output_missing') is True and resolution.get('placeholder_used') is True and
                    all(resolution.get(name) is None for name in ('response_id', 'response_raw_sha256',
                        'parsed_output_sha256', 'returned_model')), 'RECOVERY_BINDING_CHANGED')
            expected_placeholder = {'artifact_kind': 'LOCAL_FAILURE_PLACEHOLDER', 'manifest_ordinal': ordinal,
                'cache_key': request['request_key'], 'manifest_sha256': b['manifest_sha256'], 'role': 'cue',
                'provider_output': False, 'placeholder_used': True, 'cue_feature_order': list(CUE_ORDER),
                'cues': {name: 0.5 for name in CUE_ORDER}, 'cue_valid': 0}
            require(canonical(placeholder) == canonical(expected_placeholder), 'LOCAL_FAILURE_PLACEHOLDER_CHANGED')
            vector, cue_valid = np.full(6, 0.5, dtype='<f4'), 0
            vector.setflags(write=False)
            missing.append({key: frozen_failure[key] for key in frozen_failure})
        outcomes[request['role'] + '/' + idx['outcome']] += 1
        if request['role'] == 'cue':
            for sample in request['local_samples']:
                identity = _sample(sample, request['text_sha256'], request['role'])
                require(identity not in mappings, 'DUPLICATE_CUE_SAMPLE_MAPPING')
                mappings[identity] = {'text_sha256': request['text_sha256'], 'vector': vector,
                                      'cue_valid': cue_valid, 'cache_key': request['request_key']}
    require(set(cache_entries) == expected_seal_paths, 'UNVERIFIED_OR_EXTRA_CACHE_ARTIFACT')
    require(len(mappings) == len(cue_samples) and len(missing) == len(expected_missing), 'CACHE_COMPLETENESS_FAILED')
    require(completion.get('placeholder_count') == len(missing) and
            completion.get('provider_completed_valid') == b['planned_keys'] - len(missing) and
            completion.get('terminal_uncertain_transport_failure') == len(missing), 'FINAL_COUNT_EVIDENCE_CHANGED')
    require(type(failures) is list and len(failures) == len(missing) and
            [{key: item.get(key) for key in expected} for item, expected in zip(failures, missing)] == missing,
            'FAILURE_INVENTORY_CHANGED')
    report = {'status': 'FLASH_CUE_BINDING_PREFLIGHT_PASS', 'requested_model': MODEL,
        'planned_request_keys': b['planned_keys'], 'cue_request_keys': b['role_counts']['cue'],
        'zero_shot_request_keys_metadata_only': b['role_counts']['zero_shot'],
        'cue_sample_mappings': len(mappings), 'dataset_split_counts': dict(scope_counts),
        'provider_valid_cue_keys': outcomes['cue/COMPLETED_VALID'],
        'local_failure_placeholder_keys': len(missing), 'failure_identities': missing,
        'cue_order': list(CUE_ORDER), 'cue_dtype': 'float32', 'cue_dimension': 6,
        'scope': 'train + validation only', 'test_access': False, 'pro_response_use': False,
        'zero_shot_scores_loaded': False, 'raw_provider_responses_parsed': False,
        'review_text_read': False, 'labels_or_model_predictions_read': False,
        'performance_analysis_performed': False, 'sealed_cache_modified': False,
        'manifest_sha256': b['manifest_sha256'], 'cache_index_sha256': b['cache_index_sha256'],
        'final_cache_seal_sha256': b['final_cache_seal_sha256'],
        'final_package_seal_sha256': b['final_package_seal_sha256'],
        'provider_response_ids_checked': len(seen_ids), 'client_request_ids_checked': len(seen_clients)}
    return CueCache(mappings, report, b)
