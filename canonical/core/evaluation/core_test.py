"""Isolated Ott/DIF final test. Import is inert; every execution is externally bound.

seal -> run (36 fresh workers, no resume) -> metrics / diagnostics.
No checkpoint or threshold selection is performed by this module.
"""
import argparse
import hashlib
import importlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import subprocess
import sys
import traceback

DATASETS = ('ott_op_spam_corpus', 'difraud_product_reviews')
SEEDS = (42, 2024, 2025)
METHODS = {'A1': 'A', 'A2': 'A', 'M1': 'A', 'B1': 'B', 'B2': 'B', 'Revised_v1': 'B'}
IMPL = {'A1': 'ce_known_label_balanced', 'A2': 'ce_replay', 'M1': 'paper_spec_pdpl',
        'B1': 'ce_known_label_balanced', 'B2': 'paper_spec_pdpl', 'Revised_v1': 'revised_pdpl_v1'}
REPS = ('replicate_1', 'replicate_2')
sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def safe(root, relative):
    require(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative,
            'PATH_MUST_BE_RELATIVE_POSIX')
    p = PurePosixPath(relative)
    require(not p.is_absolute() and '..' not in p.parts and p.as_posix() == relative, 'PATH_ESCAPE')
    root = Path(root).resolve()
    result = (root / relative).resolve()
    require(result.is_relative_to(root), 'SYMLINK_ESCAPE')
    return result


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def checked(root, ref, public=False):
    require(re.fullmatch('[0-9a-f]{64}', ref.get('sha256', '')), 'INVALID_HASH_REFERENCE')
    p = safe(root, ref['path'])
    if public:
        require(p.name != 'test.csv' and 'hidden_truth' not in str(p), 'PRIVATE_INPUT_IN_PUBLIC_SEAL')
    data = p.read_bytes()
    require(sha(data) == ref['sha256'] and ('bytes' not in ref or len(data) == ref['bytes']),
            'ARTIFACT_CHANGED: ' + ref['path'])
    return data


def ref(root, path):
    p = Path(path).resolve()
    return {'path': p.relative_to(Path(root).resolve()).as_posix(), 'sha256': file_sha(p), 'bytes': p.stat().st_size}


def write_new(path, value):
    write_bytes(path, canonical(value) + b'\n')


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def validate_grid(grid):
    require(tuple(grid['new_core_datasets']) == DATASETS and tuple(grid['seeds']) == SEEDS
            and tuple(grid['replicates']) == REPS and grid['scope_date'] == '2026-10-10', 'WRONG_CORE_SCOPE')
    expected = {(d, s, m, r) for d in DATASETS for s in SEEDS for m in METHODS for r in REPS}
    require(len(grid['trajectories']) == 72 and len(grid['configurations']) == 36, 'REQUIRE_72_AND_36')
    actual = set()
    for job in grid['trajectories']:
        key = (job['dataset'], job['seed'], job['method'], job['replicate'])
        require(key in expected and key not in actual and type(job['seed']) is int, 'JOB_OUTSIDE_SCOPE_OR_DUPLICATE')
        actual.add(key)
        cid = f"{METHODS[job['method']]}__{job['dataset']}__seed_{job['seed']}__{job['method']}"
        require(job['configuration_id'] == cid and job['job_id'] == cid + '__' + job['replicate']
                and job['output_relative'] == 'run_outputs/' + cid + '/' + job['replicate']
                and job['protocol'] == METHODS[job['method']] and job['implementation_method_id'] == IMPL[job['method']],
                'JOB_IDENTITY_OR_PATH_CHANGED')
    require(actual == expected, 'INCOMPLETE_GRID')
    ids = set()
    for c in grid['configurations']:
        cid = c['configuration_id']
        jobs = [j for j in grid['trajectories'] if j['configuration_id'] == cid]
        require(cid not in ids and len(jobs) == 2 and c['replicate_jobs'] == [j['job_id'] for j in jobs]
                and c['pair_gate_path'] == 'run_outputs/' + cid + '/pair_gate.json', 'CONFIGURATION_CHANGED')
        require(all(c[k] == jobs[0][k] for k in ('dataset', 'seed', 'method', 'protocol', 'implementation_method_id', 'input_manifest')),
                'CONFIGURATION_JOB_MISMATCH')
        ids.add(cid)


def load_context(args):
    scope = Path(args.scope).resolve()
    raw = Path(args.test_contract).read_bytes()
    require(sha(raw) == args.test_contract_sha256, 'CURRENT_TEST_AUTHORITY_CHANGED')
    contract = json.loads(raw)
    require(contract.get('test_execution_authorized') is True and contract.get('llm_generation_authorized') is False
            and contract.get('scope_name') == scope.name and contract.get('replicate') == 'replicate_1'
            and contract.get('checkpoint_count') == 36, 'INDEPENDENT_TEST_AUTHORITY_REQUIRED')
    approval = contract.get('approval_reference', {})
    require(approval.get('approved_at') and (approval.get('user_message_id') or approval.get('user_instruction_sha256')),
            'MISSING_CURRENT_USER_APPROVAL_REFERENCE')
    grid_raw = (scope / 'ott_difraud_frozen_grid.json').read_bytes()
    require(sha(grid_raw) == contract['grid_sha256'], 'GRID_CHANGED')
    grid = json.loads(grid_raw)
    validate_grid(grid)
    package = json.loads(checked(scope, {'path': 'manifests/runner_integrity_manifest.json',
                                       'sha256': contract['runner_package_sha256']}, public=True))
    for entry in package['files']:
        checked(scope, entry, public=True)
    sources = json.loads(checked(scope, grid['source_manifest'], public=True))
    for entry in sources['source_files'] + sources['contract_copies']:
        checked(scope, entry, public=True)
    own = Path(__file__).resolve().parent
    require({x['path'] for x in contract['test_entry_files']} >= {'core_test.py', 'frozen_diagnostics.py'}, 'TEST_ENTRY_PACKAGE_INCOMPLETE')
    for entry in contract['test_entry_files']:
        checked(own, entry, public=True)
    environment = json.loads(checked(scope, contract['environment_acceptance'], public=True))
    require(environment.get('status') == 'PASS' and environment.get('grid_sha256') == contract['grid_sha256']
            and environment.get('gpu_execution_accepted') is True, 'ENVIRONMENT_NOT_ACCEPTED')
    output = safe(scope, contract['output_relative'])
    require(contract['output_relative'].startswith('formal_test_') and output != scope, 'TEST_OUTPUT_NOT_ISOLATED')
    require(not (scope / 'RUN_STOP.json').exists() and not (output / 'STOP.json').exists(), 'PREVIOUS_STOP_NO_RETRY')
    require(not list((scope / 'run_outputs').glob('**/failure.json')), 'TRAINING_FAILURE_NO_TEST')
    return {'scope': scope, 'contract': contract, 'grid': grid, 'environment': environment,
            'output': output, 'contract_sha256': sha(raw)}


def identity(job):
    common = {'dataset': job['dataset'], 'seed': job['seed'], 'method': job['implementation_method_id'], 'replicate': job['replicate']}
    return dict(common, line='C', data_protocol='B') if job['method'] == 'Revised_v1' else dict(common, line=job['protocol'])


def threshold_binding(job, completion, threshold, run, artifacts):
    """These two checkpoint_content_sha256 fields have different frozen semantics."""
    revised = job['method'] == 'Revised_v1'
    expected_content = completion['checkpoint_content_sha256'] if revised else completion['best_model_sha256']
    require(threshold['checkpoint_content_sha256'] == expected_content, 'THRESHOLD_CONTENT_BINDING')
    require(threshold['checkpoint_file_sha256'] == artifacts['best.pt']
            and threshold['run_config_sha256'] == artifacts['run_config.json']
            and threshold['validation_logits_sha256'] == artifacts['best_validation_logits.npy']
            and threshold['validation_predictions_sha256'] == artifacts['validation_predictions.csv']
            and threshold['validation_labels_sha256'] == run['context']['validation_labels_sha256']
            and threshold['test_exported'] is False and threshold['identity'] == identity(job), 'THRESHOLD_FILE_BINDINGS')
    analysis = threshold['analysis']
    value = float(analysis['selected_threshold'])
    require(math.isfinite(value) and value >= 0 and analysis['rule_id'] == 'validation_macro_f1_exact_breakpoints_v1'
            and analysis['selection_split'] == 'validation' and analysis['prediction_rule'] == 'p_fake >= threshold'
            and analysis['operating_points']['fixed_0_5']['threshold'] == .5
            and analysis['operating_points']['validation_macro_f1']['threshold'] == value, 'FROZEN_THRESHOLD_RULE_CHANGED')
    epoch = completion['selected_epoch']
    require(type(epoch) is int and 1 <= epoch <= 5, 'INVALID_SELECTED_EPOCH')
    phase = completion['selected_phase'] if revised else ('ce' if job['method'] in ('A1', 'A2', 'B1') else 'joint')
    if revised:
        require(completion['selected_global_step'] == epoch * 200 == threshold['selected_global_step']
                and threshold['selected_phase'] == phase and phase == ('warmup' if epoch == 1 else f'revised_round_{epoch - 1}'), 'REVISED_SELECTION_CHANGED')
    return {'best_epoch': epoch, 'best_global_step': epoch * 200, 'best_phase': phase,
            'threshold_content_sha256': expected_content, 'model_state_sha256': completion['best_model_sha256'],
            'projector_content_sha256': completion.get('best_projector_sha256'),
            'checkpoint_content_sha256': completion.get('checkpoint_content_sha256'),
            'selected_threshold': value, 'selected_threshold_hex': value.hex(), 'fixed_threshold': .5}


def seal_training(ctx):
    scope, grid, contract = ctx['scope'], ctx['grid'], ctx['contract']
    require(not ctx['output'].exists(), 'EXISTING_TEST_STAGE_NO_NEW_SEAL')
    completion_path = Path(contract['training_completion_path']).resolve()
    queue = read(completion_path)
    require(queue.get('status') == 'PASS' and queue.get('trajectories') == 72 and queue.get('pair_gates') == 36
            and queue.get('release_sha256') == contract['release_sha256'] and queue.get('test_started') is False
            and queue.get('formal_test_replicate') == 'replicate_1' and queue.get('formal_test_exports') == 36
            and set(queue['pair_gate_bindings']) == {c['configuration_id'] for c in grid['configurations']}, 'QUEUE_COMPLETION_REQUIRED')
    evidence, bindings = [], []
    for c in grid['configurations']:
        gate_path = safe(scope, c['pair_gate_path'])
        gate = read(gate_path)
        require(file_sha(gate_path) == queue['pair_gate_bindings'][c['configuration_id']], 'QUEUE_GATE_BINDING_CHANGED')
        require(gate['status'] == 'PASS' and gate['configuration_id'] == c['configuration_id']
                and gate['grid_sha256'] == contract['grid_sha256'] and gate['runner_package_sha256'] == contract['runner_package_sha256']
                and gate['full_steps_per_replicate'] == 1000 and gate['max_abs_validation_logit_diff'] == 0
                and gate['checks'] and all(x['passed'] is True for x in gate['checks'])
                and gate['test_exported'] is False and gate['hidden_U_audit_performed'] is False, 'PAIR_GATE_FAILED')
        evidence.append(ref(scope, gate_path))
        for rep in REPS:
            job = next(j for j in grid['trajectories'] if j['job_id'] == c['configuration_id'] + '__' + rep)
            directory = safe(scope, job['output_relative'])
            complete = read(directory / 'completion.json')
            cr = ref(scope, directory / 'completion.json')
            require(gate['replicate_bindings'][rep]['completion_sha256'] == cr['sha256'], 'GATE_COMPLETION_CHANGED')
            evidence.append(cr)
            expected_status = ('COMPLETE_REPLICATE_GATE_PENDING' if job['method'] == 'Revised_v1' else
                               'COMPLETE_A3_REPLICATE_GATE_PENDING' if job['method'] in ('M1', 'B2') else 'COMPLETE_CE_REPLICATE_GATE_PENDING')
            require(complete['status'] == expected_status and complete['optimizer_steps'] == 1000
                    and complete['test_exported'] is False and complete['identity'] == identity(job), 'INCOMPLETE_TRAINING')
            require(complete.get('hidden_U_audit_performed', False) is False, 'EARLY_HIDDEN_TRUTH_ACCESS')
            artifacts = complete['artifacts']
            require({p.name for p in directory.iterdir() if p.is_file()} == set(artifacts) | {'completion.json'}, 'TRAINING_INVENTORY_CHANGED')
            for name, digest in artifacts.items():
                require(PurePosixPath(name).name == name and 'test' not in name.lower() and name != 'failure.json', 'UNSAFE_TRAINING_ARTIFACT')
                p = safe(directory, name)
                require(file_sha(p) == digest, 'TRAINING_ARTIFACT_CHANGED: ' + str(p))
            run = read(directory / 'run_config.json')
            context = run['context']
            require(context['grid_sha256'] == contract['grid_sha256']
                    and context['runner_package_sha256'] == contract['runner_package_sha256']
                    and context['stage'] == scope.name and context['test_files_opened'] == 0
                    and context['hidden_truth_access'] is False, 'RUN_SCOPE_CHANGED')
            require(run['common'] == grid['revised_common_config' if job['method'] == 'Revised_v1' else 'common_config'], 'COMMON_CONFIG_CHANGED')
            manifest = json.loads(checked(scope, job['input_manifest'], public=True))
            require(context['data'] == manifest['provenance'], 'TRAIN_DATA_BINDING_CHANGED')
            threshold = read(directory / 'thresholds.json')
            require(threshold['analysis'] == read(directory / 'validation_analysis.json'), 'VALIDATION_ANALYSIS_CHANGED')
            bound = threshold_binding(job, complete, threshold, run, artifacts)
            sidecar_path = directory.parent / ('access_' + rep + '.json')
            sidecar = read(sidecar_path)
            require(file_sha(sidecar_path) == gate['replicate_bindings'][rep]['access_sidecar_sha256']
                    and sidecar['completion_sha256'] == cr['sha256'] and sidecar['job_id'] == job['job_id']
                    and sidecar['hidden_truth_allowed'] is False and sidecar['test_exported'] is False
                    and sidecar['access']['read_allowlist_enforced'] is True and sidecar['access']['test_files_read'] == 0
                    and not sidecar['access']['denied_accesses'], 'ACCESS_BOUNDARY_FAILED')
            evidence.append(ref(scope, sidecar_path))
            require(artifacts['sampling_trajectory.jsonl'] == gate['replicate_bindings'][rep]['sampling_trajectory_sha256'], 'SAMPLING_GATE_BINDING')
            if rep == 'replicate_1':
                bindings.append({'job': job, **bound, 'checkpoint': ref(scope, directory / 'best.pt'),
                                 'completion': cr, 'thresholds': ref(scope, directory / 'thresholds.json'),
                                 'pair_gate': ref(scope, gate_path), 'artifacts': artifacts})
    require(len(bindings) == 36 and len(evidence) == 180, 'FULL_GRID_NOT_SEALED')
    seal = {'status': 'ALL_72_COMPLETE_36_GATES_36_CHECKPOINTS_THRESHOLDS_SEALED',
            'test_contract_sha256': ctx['contract_sha256'], 'grid_sha256': contract['grid_sha256'],
            'runner_package_sha256': contract['runner_package_sha256'], 'evidence': evidence,
            'bindings': bindings, 'dataset_bindings': grid['dataset_bindings'],
            'training_completion': {'path': str(completion_path), 'sha256': file_sha(completion_path)},
            'test_files_read': 0, 'hidden_training_labels_read': False}
    write_new(ctx['output'] / 'training_selection_seal.json', seal)
    return seal


def load_seal(ctx):
    p = ctx['output'] / 'training_selection_seal.json'
    seal = read(p)
    completion_path = Path(ctx['contract']['training_completion_path']).resolve()
    require(seal['training_completion'] == {'path': str(completion_path), 'sha256': file_sha(completion_path)}, 'QUEUE_COMPLETION_CHANGED')
    queue = read(completion_path)
    expected_evidence = {}
    for c in ctx['grid']['configurations']:
        gate_path = c['pair_gate_path']
        expected_evidence[gate_path] = queue['pair_gate_bindings'][c['configuration_id']]
        gate = json.loads(checked(ctx['scope'], {'path': gate_path, 'sha256': expected_evidence[gate_path]}, public=True))
        pair = 'run_outputs/' + c['configuration_id']
        for rep in REPS:
            expected_evidence[pair + '/' + rep + '/completion.json'] = gate['replicate_bindings'][rep]['completion_sha256']
            expected_evidence[pair + '/access_' + rep + '.json'] = gate['replicate_bindings'][rep]['access_sidecar_sha256']
    require(len(seal['evidence']) == 180 and {e['path']: e['sha256'] for e in seal['evidence']} == expected_evidence,
            'FULL_72_AND_36_SEAL_INVENTORY_CHANGED')
    require(seal['status'] == 'ALL_72_COMPLETE_36_GATES_36_CHECKPOINTS_THRESHOLDS_SEALED'
            and seal['test_contract_sha256'] == ctx['contract_sha256'] and seal['grid_sha256'] == ctx['contract']['grid_sha256']
            and seal['runner_package_sha256'] == ctx['contract']['runner_package_sha256']
            and seal['dataset_bindings'] == ctx['grid']['dataset_bindings'], 'SEAL_AUTHORITY_CHANGED')
    expected = [j for c in ctx['grid']['configurations'] for j in ctx['grid']['trajectories']
                if j['configuration_id'] == c['configuration_id'] and j['replicate'] == 'replicate_1']
    require([b['job'] for b in seal['bindings']] == expected and len(expected) == 36, 'SEALED_CHECKPOINT_SCOPE_CHANGED')
    for item in seal['evidence']:
        checked(ctx['scope'], item, public=True)
    for b in seal['bindings']:
        checked(ctx['scope'], b['thresholds'], public=True)
        complete = json.loads(checked(ctx['scope'], b['completion'], public=True))
        directory = safe(ctx['scope'], b['job']['output_relative'])
        run_path = directory / 'run_config.json'
        require(file_sha(run_path) == complete['artifacts']['run_config.json'], 'RUN_CONFIG_CHANGED')
        run = read(run_path)
        verified = threshold_binding(b['job'], complete, read(safe(ctx['scope'], b['thresholds']['path'])), run, complete['artifacts'])
        require(all(b[k] == v for k, v in verified.items()) and b['artifacts'] == complete['artifacts'], 'SEAL_SELECTION_CHANGED')
        require(b['checkpoint']['path'] == b['job']['output_relative'] + '/best.pt'
                and b['checkpoint']['sha256'] == complete['artifacts']['best.pt'], 'SEALED_CHECKPOINT_REFERENCE_CHANGED')
    return seal


def frozen_imports(ctx, gpu=False):
    env = ctx['environment']
    require(env['python_executable'] == sys.executable and env['python_version'] == platform.python_version()
            and env['platform_system'] == platform.system(), 'ACCEPTED_PYTHON_CHANGED')
    for name, version in env['library_versions'].items():
        require(importlib.metadata.version(name) == version, 'DEPENDENCY_CHANGED: ' + name)
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'OMP_NUM_THREADS': '4',
                       'MKL_NUM_THREADS': '4', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}.items():
        os.environ[key] = value
    source = ctx['scope'] / 'runner/frozen'
    sys.path.insert(0, str(source))
    for name in ('canonical_runtime', 'canonical_ce_runtime', 'model', 'reproducibility', 'canonical_evaluation'):
        module = importlib.import_module('pdpl_frd.' + name)
        require(Path(module.__file__).resolve().is_relative_to(source.resolve()), 'WRONG_FROZEN_IMPORT')
    if gpu:
        require(ctx['contract']['device'] == 'cuda:0', 'GPU_DEVICE_CHANGED')


def raw_split(ctx, dataset, split, labels=False):
    """Hash complete immutable bytes, but do not parse a label column for inference."""
    import pandas as pd
    require(dataset in DATASETS and split in ('train', 'test'), 'RAW_SPLIT_OUTSIDE_SCOPE')
    load_seal(ctx)
    if labels and split == 'test':
        verify_predictions(ctx)
    binding = ctx['grid']['dataset_bindings'][dataset]['test_metadata_only' if split == 'test' else 'train']
    data = safe(Path(ctx['contract']['data_root']).resolve(), dataset + '/' + split + '.csv').read_bytes()
    require(sha(data) == binding['sha256'], 'FROZEN_RAW_DATA_CHANGED')
    columns = ['sample_id', 'review_text', 'dataset_protocol', 'source_split'] + (['label'] if labels else [])
    frame = pd.read_csv(io.BytesIO(data), usecols=columns)
    require(len(frame) == binding['rows'] and not frame['sample_id'].isna().any()
            and not frame['sample_id'].duplicated().any() and frame['dataset_protocol'].eq('mixed_dedup_v1').all()
            and frame['source_split'].eq('test' if split == 'test' else 'train').all(), 'FROZEN_RAW_SCHEMA_CHANGED')
    if labels:
        require(frame['label'].isin([0, 1]).all(), 'NONBINARY_LABELS')
    return frame


def save_array(root, name, array):
    import numpy as np
    path = safe(root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    return ref(root, path)


def claim_attempt(root, name, value):
    require(not (root / (name + '.completion.json')).exists(), 'COMPLETED_FORWARD_NO_RETRY')
    write_new(root / (name + '.intent.json'), value)


def materialize(ctx, seal):
    frozen_imports(ctx)
    import numpy as np
    from transformers import AutoTokenizer
    from pdpl_frd.canonical_runtime import verify_model_cache
    common = ctx['grid']['common_config']
    snapshot = Path(ctx['environment']['model_snapshot'])
    verify_model_cache(snapshot, ctx['grid']['official_model_manifest'], common)
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)
    datasets = {}
    for dataset in DATASETS:
        frame = raw_split(ctx, dataset, 'test', labels=False)
        ids = frame['sample_id'].astype(str).tolist()
        tokens = tokenizer(frame['review_text'].fillna('').astype(str).tolist(), max_length=common['max_length'],
                           truncation=True, padding='max_length', return_tensors='np')
        require(set(tokens) == {'input_ids', 'attention_mask'}, 'TOKENIZER_OUTPUT_CHANGED')
        refs = {k: save_array(ctx['output'], 'inputs/' + dataset + '/' + k + '.npy', np.asarray(v, dtype=np.int64))
                for k, v in tokens.items()}
        path = ctx['output'] / 'inputs' / dataset / 'sample_ids.json'
        write_new(path, ids)
        datasets[dataset] = {'tokens': refs, 'sample_ids': ref(ctx['output'], path), 'rows': len(ids),
                             'source_sha256': seal['dataset_bindings'][dataset]['test_metadata_only']['sha256']}
    write_new(ctx['output'] / 'inference_inputs.json', {'datasets': datasets, 'labels_parsed': False,
              'training_selection_seal_sha256': file_sha(ctx['output'] / 'training_selection_seal.json')})


def verify_checkpoint_content(checkpoint, binding, digest):
    require(digest(checkpoint['model']) == binding['model_state_sha256'], 'CHECKPOINT_MODEL_CHANGED')
    if binding['checkpoint_content_sha256'] is not None:
        require(digest(checkpoint) == binding['checkpoint_content_sha256'], 'FULL_CHECKPOINT_CHANGED')
    projector = checkpoint.get('projector')
    ce = binding['job']['method'] in ('A1', 'A2', 'B1')
    warmup = binding['job']['method'] == 'Revised_v1' and binding['best_phase'] == 'warmup'
    require((projector is None) == (ce or warmup), 'MATCHING_PROJECTOR_REQUIRED')
    if binding['projector_content_sha256'] is not None:
        require(digest(projector) == binding['projector_content_sha256'], 'PROJECTOR_HASH_CHANGED')
    require(checkpoint.get('global_step', checkpoint.get('state', {}).get('optimizer_steps')) == binding['best_global_step'], 'BEST_STEP_CHANGED')
    if 'epoch' in checkpoint:
        require(checkpoint['epoch'] == binding['best_epoch'], 'BEST_EPOCH_CHANGED')
    if 'phase' in checkpoint:
        require(checkpoint['phase'] == binding['best_phase'], 'BEST_PHASE_CHANGED')
    return ce, warmup, projector


def load_checkpoint(path, binding, torch):
    # Authenticate and deserialize one descriptor, so a path replacement cannot
    # swap a different checkpoint between the integrity check and torch.load.
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
        require(h.hexdigest() == binding['checkpoint']['sha256']
                and before.st_size == binding['checkpoint']['bytes'], 'CHECKPOINT_FILE_CHANGED')
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
        after = os.fstat(stream.fileno())
        require((before.st_ino, before.st_size, before.st_mtime_ns) ==
                (after.st_ino, after.st_size, after.st_mtime_ns), 'CHECKPOINT_CHANGED_DURING_READ')
        return checkpoint


def worker(ctx, index):
    import numpy as np
    seal = load_seal(ctx)
    require(type(index) is int and 0 <= index < 36, 'WORKER_SCOPE')
    b = seal['bindings'][index]
    root = ctx['output']
    queue = read(root / 'run.intent.json')
    require(queue['seal_sha256'] == file_sha(root / 'training_selection_seal.json')
            and queue['test_contract_sha256'] == ctx['contract_sha256'], 'QUEUE_INTENT_CHANGED')
    frozen_imports(ctx, gpu=True)
    import torch
    from pdpl_frd import canonical_runtime, canonical_ce_runtime, model as frozen_model, reproducibility, canonical_evaluation
    canonical_runtime.configure(b['job']['seed'])
    require(torch.cuda.is_available() and torch.get_default_dtype() == torch.float32
            and reproducibility.execution_settings() == ctx['environment']['execution_settings'], 'GPU_EXECUTION_PROFILE_CHANGED')
    if 'gpu_name' in ctx['contract']:
        require(torch.cuda.get_device_name(0) == ctx['contract']['gpu_name'], 'GPU_IDENTITY_CHANGED')
    inputs = read(root / 'inference_inputs.json')
    require(inputs['training_selection_seal_sha256'] == queue['seal_sha256'] and inputs['labels_parsed'] is False, 'INPUT_SEAL_CHANGED')
    item = inputs['datasets'][b['job']['dataset']]
    ids = json.loads(checked(root, item['sample_ids']))
    require(len(ids) == len(set(ids)) == item['rows'] == seal['dataset_bindings'][b['job']['dataset']]['test_metadata_only']['rows'], 'INPUT_ROWS_CHANGED')
    tokens = {k: np.load(io.BytesIO(checked(root, value)), allow_pickle=False) for k, value in item['tokens'].items()}
    require(set(tokens) == {'input_ids', 'attention_mask'} and all(v.dtype == np.int64 and v.shape == (len(ids), 256) for v in tokens.values()), 'TOKENS_CHANGED')
    intent = {'job_id': b['job']['job_id'], 'seal_sha256': queue['seal_sha256'], 'test_contract_sha256': ctx['contract_sha256'],
              'checkpoint': b['checkpoint'], 'inference_inputs_sha256': file_sha(root / 'inference_inputs.json'),
              'status': 'ONE_FORWARD_EXPORT_ATTEMPT_NO_RETRY', 'labels_parsed': False}
    name = f'attempts/{index:02d}'
    claim_attempt(root, name, intent)
    checkpoint_path = safe(ctx['scope'], b['checkpoint']['path'])
    checkpoint = load_checkpoint(checkpoint_path, b, torch)
    ce, warmup, projector = verify_checkpoint_content(checkpoint, b, reproducibility.state_sha256)
    common = ctx['grid']['common_config']
    snapshot = Path(ctx['environment']['model_snapshot'])
    canonical_runtime.verify_model_cache(snapshot, ctx['grid']['official_model_manifest'], common)
    model = (canonical_ce_runtime.SharedCEModel(lambda: frozen_model.TransformerTextEncoder(str(snapshot), local_files_only=True),
              common['hidden_dim'], common['dropout'], b['job']['seed']) if ce else
              canonical_runtime.make_transformer_model(snapshot, common, b['job']['seed']))
    model.load_state_dict(checkpoint['model'], strict=True)
    require(reproducibility.state_sha256(model.state_dict()) == b['model_state_sha256'], 'RESTORED_MODEL_CHANGED')
    del checkpoint
    model.eval().requires_grad_(False)
    model.to(ctx['contract']['device'])
    results = []
    with torch.no_grad():
        for start in range(0, len(ids), common['evaluation_batch_size']):
            batch = {k: torch.tensor(v[start:start + common['evaluation_batch_size']], device=ctx['contract']['device']) for k, v in tokens.items()}
            batch_name = f'forwards/{index:02d}/{start:06d}'
            claim_attempt(root, batch_name, {'job_id': b['job']['job_id'], 'first_row': start,
                          'last_row_exclusive': min(start + common['evaluation_batch_size'], len(ids)),
                          'checkpoint_attempt_sha256': file_sha(root / (name + '.intent.json'))})
            if ce:
                logits = model(batch)
            elif warmup:
                base = model.encoder(**batch)
                semantic = torch.nn.functional.normalize(model.semantic_learner(base), p=2, dim=-1)
                logits = model.classifier(semantic).squeeze(-1)
            else:
                logits = model(batch, projector=projector, projection_residual=ctx['grid']['paper_spec_math']['projection_delta'])['fake_logit']
            require(logits.dtype == torch.float32, 'LOGIT_PRECISION_CHANGED')
            results.append(logits.detach().cpu().numpy())
            write_new(root / (batch_name + '.completion.json'), {'logits_sha256': reproducibility.state_sha256(results[-1]),
                      'intent_sha256': file_sha(root / (batch_name + '.intent.json'))})
    logits = np.concatenate(results)
    require(logits.shape == (len(ids),) and np.isfinite(logits).all(), 'INVALID_PREDICTIONS')
    scores = canonical_evaluation.probabilities(logits)
    artifacts = {'sample_ids': item['sample_ids']}
    for key, value in {'raw_logits': logits, 'probabilities': scores, 'fixed_predictions': (scores >= .5).astype(np.uint8),
                       'selected_predictions': (scores >= float.fromhex(b['selected_threshold_hex'])).astype(np.uint8)}.items():
        artifacts[key] = save_array(root, f'predictions/{index:02d}/{key}.npy', value)
    write_new(root / (name + '.completion.json'), {**intent, 'status': 'PREDICTIONS_COMPLETE_NO_LABELS',
              'intent_sha256': file_sha(root / (name + '.intent.json')), 'artifacts': artifacts,
              'metrics_computed': False, 'optimizer_instantiated': False})


def prediction_entries(ctx, seal):
    root, entries = ctx['output'], []
    for index, b in enumerate(seal['bindings']):
        name = f'attempts/{index:02d}'
        intent, receipt = read(root / (name + '.intent.json')), read(root / (name + '.completion.json'))
        require(receipt['status'] == 'PREDICTIONS_COMPLETE_NO_LABELS' and receipt['labels_parsed'] is False
                and receipt['metrics_computed'] is False and receipt['optimizer_instantiated'] is False
                and receipt['job_id'] == b['job']['job_id'] and receipt['checkpoint'] == b['checkpoint']
                and receipt['seal_sha256'] == file_sha(root / 'training_selection_seal.json')
                and receipt['test_contract_sha256'] == ctx['contract_sha256']
                and receipt['intent_sha256'] == file_sha(root / (name + '.intent.json'))
                and receipt['inference_inputs_sha256'] == file_sha(root / 'inference_inputs.json'), 'PREDICTION_RECEIPT_CHANGED')
        require(all(receipt[k] == v for k, v in intent.items() if k != 'status'), 'INTENT_COMPLETION_CHANGED')
        require(set(receipt['artifacts']) == {'sample_ids', 'raw_logits', 'probabilities', 'fixed_predictions', 'selected_predictions'}, 'PREDICTION_EXPORT_INCOMPLETE')
        for entry in receipt['artifacts'].values():
            checked(root, entry)
        entries.append(ref(root, root / (name + '.completion.json')))
    return entries


def verify_predictions(ctx):
    seal = load_seal(ctx)
    inventory = read(ctx['output'] / 'all_predictions_seal.json')
    require(inventory == {'status': 'ALL_36_PREDICTIONS_SEALED_NO_LABELS',
              'training_selection_seal_sha256': file_sha(ctx['output'] / 'training_selection_seal.json'),
              'test_contract_sha256': ctx['contract_sha256'], 'entries': prediction_entries(ctx, seal)}, 'ALL_PREDICTIONS_SEAL_CHANGED')
    return seal


def run(ctx, args):
    seal = load_seal(ctx)
    claim_attempt(ctx['output'], 'run', {'seal_sha256': file_sha(ctx['output'] / 'training_selection_seal.json'),
                  'test_contract_sha256': ctx['contract_sha256'], 'status': 'ONE_QUEUE_NO_RETRY'})
    materialize(ctx, seal)
    for index in range(36):
        subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--scope', str(ctx['scope']),
                        '--test-contract', str(Path(args.test_contract).resolve()), '--test-contract-sha256', args.test_contract_sha256,
                        '--command', 'worker', '--worker-index', str(index)], check=True)
    write_new(ctx['output'] / 'all_predictions_seal.json', {'status': 'ALL_36_PREDICTIONS_SEALED_NO_LABELS',
              'training_selection_seal_sha256': file_sha(ctx['output'] / 'training_selection_seal.json'),
              'test_contract_sha256': ctx['contract_sha256'], 'entries': prediction_entries(ctx, seal)})
    write_new(ctx['output'] / 'run.completion.json', {'status': 'ALL_36_DONE', 'prediction_seal': ref(ctx['output'], ctx['output'] / 'all_predictions_seal.json')})


def metrics(ctx):
    import numpy as np
    seal = verify_predictions(ctx)
    frozen_imports(ctx)
    from pdpl_frd import canonical_evaluation as evaluator
    from sklearn.metrics import average_precision_score
    claim_attempt(ctx['output'], 'metrics', {'prediction_seal_sha256': file_sha(ctx['output'] / 'all_predictions_seal.json')})
    frames = {d: raw_split(ctx, d, 'test', labels=True) for d in DATASETS}
    rows = []
    for index, b in enumerate(seal['bindings']):
        artifacts = read(ctx['output'] / f'attempts/{index:02d}.completion.json')['artifacts']
        ids = json.loads(checked(ctx['output'], artifacts['sample_ids']))
        frame = frames[b['job']['dataset']]
        require(ids == frame['sample_id'].astype(str).tolist(), 'LABEL_ORDER_CHANGED')
        arrays = {k: np.load(io.BytesIO(checked(ctx['output'], artifacts[k])), allow_pickle=False)
                  for k in ('raw_logits', 'probabilities', 'fixed_predictions', 'selected_predictions')}
        scores = evaluator.probabilities(arrays['raw_logits'])
        require(np.array_equal(scores, arrays['probabilities'])
                and np.array_equal(scores >= .5, arrays['fixed_predictions'])
                and np.array_equal(scores >= b['selected_threshold'], arrays['selected_predictions']), 'SCORE_OR_PREDICTION_CHANGED')
        labels = frame['label'].to_numpy()
        rows.append({'identity': b['job'], 'checkpoint': b['checkpoint'], 'selected_threshold_hex': b['selected_threshold_hex'],
                     'ap': float(average_precision_score(labels, scores)),
                     'operating_points': {'fixed_0_5': evaluator.operating_metrics(labels, scores, .5),
                      'validation_macro_f1': evaluator.operating_metrics(labels, scores, b['selected_threshold'])}})
    write_new(ctx['output'] / 'metrics.completion.json', {'status': 'COMPLETE', 'test_contract_sha256': ctx['contract_sha256'],
              'prediction_seal_sha256': file_sha(ctx['output'] / 'all_predictions_seal.json'), 'AP_once_per_score_vector': True,
              'rows': rows, 'threshold_reselected': False, 'checkpoint_reselected': False})


def diagnostics(ctx):
    from frozen_diagnostics import epoch_diagnostics, round_diagnostics
    seal = load_seal(ctx)
    require(ctx['contract'].get('post_training_diagnostics_authorized') is True, 'RETROSPECTIVE_AUTHORITY_REQUIRED')
    claim_attempt(ctx['output'], 'diagnostics', {'training_selection_seal_sha256': file_sha(ctx['output'] / 'training_selection_seal.json')})
    frames = {d: raw_split(ctx, d, 'train', labels=True) for d in DATASETS}
    results = []
    for b in seal['bindings']:
        job = b['job']
        if job['method'] in ('A1', 'A2', 'B1'):
            results.append({'job': job, 'diagnostics': 'not_applicable_no_mining'})
            continue
        mask = json.loads(checked(ctx['scope'], next(c['mask_file'] for c in ctx['grid']['configurations'] if c['configuration_id'] == job['configuration_id']), public=True))
        frame = frames[job['dataset']]
        indices = mask['U']['indices']
        ids = [str(frame.iloc[i]['sample_id']) for i in indices]
        require(ids == mask['U']['sample_ids'], 'TRAINING_TRUTH_MASK_ALIGNMENT')
        truth = {i: {'sample_id': sid, 'hidden_label': int(frame.iloc[i]['label'])} for i, sid in zip(indices, ids)}
        previous, rounds = set(), []
        revised = job['method'] == 'Revised_v1'
        for n in range(1, 5 if revised else 6):
            name = f'round_{n}_gate.json' if revised else f'epoch_{n}_mining.json'
            path = safe(ctx['scope'], job['output_relative']) / name
            require(file_sha(path) == b['artifacts'][name], 'MINING_RECORD_CHANGED')
            record = read(path)
            row, previous = (round_diagnostics(record, truth, previous) if revised else epoch_diagnostics(record, truth, previous))
            if revised:
                row.update({key: record[key] for key in ('R_below', 'R_equal', 'R_above')})
            rounds.append(row)
        results.append({'job': job, 'rounds': rounds, 'training_pool_only': True,
                        'A_precision_interpretation': ctx['grid']['diagnostics']['A_precision'] if job['method'] == 'M1' else None})
    write_new(ctx['output'] / 'diagnostics.completion.json', {'status': 'COMPLETE', 'results': results,
              'training_selection_seal_sha256': file_sha(ctx['output'] / 'training_selection_seal.json'),
              'feedback_to_training': False, 'test_labels_used': False, 'definition': ctx['grid']['diagnostics']})


def no_network(event, args):
    if event in ('socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'socket.bind'):
        raise PermissionError('NETWORK_FORBIDDEN_IN_FORMAL_TEST')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', required=True)
    parser.add_argument('--test-contract', required=True)
    parser.add_argument('--test-contract-sha256', required=True)
    parser.add_argument('--command', required=True, choices=('seal', 'run', 'worker', 'metrics', 'diagnostics'))
    parser.add_argument('--worker-index', type=int)
    args = parser.parse_args()
    sys.addaudithook(no_network)
    ctx = None
    try:
        ctx = load_context(args)
        if args.command == 'seal':
            seal_training(ctx)
        elif args.command == 'run':
            run(ctx, args)
        elif args.command == 'worker':
            worker(ctx, args.worker_index)
        elif args.command == 'metrics':
            metrics(ctx)
        else:
            diagnostics(ctx)
        print(json.dumps({'status': 'PASS', 'command': args.command}))
    except Exception as exc:
        failure = {'status': 'STOP_NO_RETRY_OR_OTHER_CONFIGURATION', 'command': args.command,
                   'error_type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc(),
                   'test_contract_sha256': args.test_contract_sha256, 'entry_sha256': file_sha(__file__)}
        if ctx is not None and not (ctx['output'] / 'STOP.json').exists():
            write_new(ctx['output'] / 'STOP.json', failure)
        print(json.dumps(failure), file=sys.stderr, flush=True)
        raise SystemExit(2)


if __name__ == '__main__':
    main()
