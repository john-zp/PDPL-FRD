"""Full-budget, exact supplementary repeat gate. No training or test-data reads."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import sys

DATASETS = ('amazon_cg_or', 'bfrd_bengali', 'ott_op_spam_corpus', 'difraud_product_reviews')
SEEDS = (42, 2024, 2025)
REPS = ('replicate_1', 'replicate_2')
ABLATIONS = ('no_mining', 'no_disentanglement', 'no_preference_loss', 'no_reward_calibration')
PSEUDO = 'pseudolabel'
SETFIT = 'setfit'
SCIENTIFIC_METHODS = {PSEUDO: 'usb_pseudolabel_matched_roberta', SETFIT: 'setfit_labse'}
METHODS = ABLATIONS
STEPS, EPOCHS = 1000, 5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def safe(root, relative):
    require(isinstance(relative, str) and relative and '\\' not in relative and ':' not in relative,
            'RELATIVE_POSIX_PATH_REQUIRED')
    p = PurePosixPath(relative)
    require(not p.is_absolute() and '..' not in p.parts and p.as_posix() == relative, 'PATH_ESCAPE')
    root = Path(root).resolve()
    result = (root / relative).resolve()
    require(result.is_relative_to(root), 'SYMLINK_ESCAPE')
    return result


def ref(root, path):
    p = Path(path).resolve()
    return {'path': p.relative_to(Path(root).resolve()).as_posix(), 'sha256': file_sha(p), 'bytes': p.stat().st_size}


def checked(root, entry):
    path = safe(root, entry['path'])
    require(path.name != 'test.csv' and 'hidden_truth' not in str(path), 'PRIVATE_INPUT_NOT_ALLOWED')
    data = path.read_bytes()
    require(digest(data) == entry['sha256'] and ('bytes' not in entry or len(data) == entry['bytes']),
            'ARTIFACT_CHANGED: ' + entry['path'])
    return data


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(canonical(value) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())


def identity(job):
    return {'dataset': job['dataset'], 'line': job['protocol'], 'seed': job['seed'],
            'method': SCIENTIFIC_METHODS.get(job['method'], job['method']), 'replicate': job['replicate']}


def method_jobs(grid, method):
    require(method in METHODS, 'METHOD_OUTSIDE_SCOPE')
    jobs = [j for j in grid['trajectories'] if j['method'] == method]
    expected = {(d, p, s, r) for d in DATASETS for p in ('A', 'B') for s in SEEDS for r in REPS}
    keys = [(j['dataset'], j['protocol'], j['seed'], j['replicate']) for j in jobs]
    require(len(jobs) == 48 and set(keys) == expected, 'METHOD_REQUIRES_ALL_48_TRAJECTORIES')
    for job in jobs:
        cid = f"{job['protocol']}__{job['dataset']}__seed_{job['seed']}__{method}"
        require(type(job['seed']) is int and job['configuration_id'] == cid
                and job['job_id'] == cid + '__' + job['replicate']
                and job['output_relative'] == 'run_outputs/' + cid + '/' + job['replicate'], 'JOB_IDENTITY_CHANGED')
    return sorted(jobs, key=lambda j: j['job_id'])


def imports(scope):
    source = Path(scope).resolve() / 'src/runner/frozen'
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(Path(scope).resolve() / 'src/engines'))
    from pdpl_frd import reproducibility, canonical_evaluation
    require(Path(reproducibility.__file__).resolve().is_relative_to(source), 'WRONG_FROZEN_IMPORT')
    return reproducibility.state_sha256, canonical_evaluation


def required_files(method):
    names = {'run_config.json', 'initialization.json', 'sampling_trajectory.jsonl', 'training_trajectory.jsonl',
             'final_state.json', 'validation_analysis.json', 'thresholds.json', 'validation_predictions.csv',
             'best_validation_logits.npy', 'best.pt', 'sampling_manifest.json'}
    if method not in ABLATIONS:
        names.add('file_access_audit.json')
    if method == SETFIT:
        names.add('official_pair_list.npy')
    for epoch in range(1, EPOCHS + 1):
        names.update({f'epoch_{epoch}_state.json', f'epoch_{epoch}_validation.json', f'epoch_{epoch}_validation_logits.npy'})
        if method in ABLATIONS:
            names.update({f'epoch_{epoch}_mining.json', f'epoch_{epoch}_projector.pt'})
            if method != 'no_mining':
                names.add(f'epoch_{epoch}_mining_scores.npy')
    return names


def authenticated_run(scope, job):
    directory = safe(scope, job['output_relative'])
    complete = read(directory / 'completion.json')
    require(complete['identity'] == identity(job), 'COMPLETION_IDENTITY_CHANGED')
    expected = 'COMPLETE_MECHANISM_REPLICATE_GATE_PENDING' if job['method'] in ABLATIONS else 'COMPLETE_BASELINE_REPLICATE_GATE_PENDING'
    require(complete['status'] == expected and complete['optimizer_steps'] == STEPS
            and complete['test_exported'] is False and not complete.get('hidden_U_audit_performed', False)
            and not complete.get('anomalies'), 'INCOMPLETE_OR_EARLY_TEST_RUN')
    artifacts = complete['artifacts']
    require(required_files(job['method']) <= set(artifacts), 'REQUIRED_ARTIFACTS_MISSING')
    require({p.name for p in directory.iterdir() if p.is_file()} == set(artifacts) | {'completion.json'}, 'ARTIFACT_INVENTORY_CHANGED')
    for name, expected_hash in artifacts.items():
        require(PurePosixPath(name).name == name and 'test' not in name.lower() and name != 'failure.json', 'UNSAFE_TRAINING_ARTIFACT')
        require(file_sha(safe(directory, name)) == expected_hash, 'TRAINING_ARTIFACT_CHANGED: ' + name)
    return directory, complete


def input_rows(scope, job):
    binding = json.loads(checked(scope, job['input_manifest']))
    names = ('known_train', 'validation') if job['method'] == 'no_mining' else ('known_train', 'observed_train', 'validation')
    result = {}
    for name in names:
        rows = [json.loads(line) for line in checked(scope, binding['files'][name]).splitlines()]
        allowed = {'original_row_index', 'sample_id', 'text', 'observed_label', 'group', 'group_key'}
        require(rows and all(set(r) <= allowed and {'sample_id', 'observed_label'} <= set(r) for r in rows), 'UNEXPECTED_OBSERVED_FIELDS')
        require(len({r['sample_id'] for r in rows}) == len(rows), 'DUPLICATE_OBSERVED_IDS')
        require(all(type(r['observed_label']) is int and r['observed_label'] in (-1, 0, 1) for r in rows), 'INVALID_OBSERVED_TARGETS')
        if name in ('known_train', 'validation'):
            require(set(r['observed_label'] for r in rows) == {0, 1}, 'KNOWN_OR_VALIDATION_LABELS_INVALID')
        result[name] = rows
    return binding, result


def validate_checkpoint(checkpoint, completion, method, state_sha):
    """Check actual serialized state, including SetFit's predictor and null P."""
    state = checkpoint['state']
    model = {'body': checkpoint['model'], 'head': checkpoint['head']} if method == SETFIT else checkpoint['model']
    require(state_sha(model) == completion['best_model_sha256'] == state['model_sha256'], 'CHECKPOINT_MODEL_CHANGED')
    require(checkpoint['epoch'] == completion['selected_epoch'] and state['optimizer_steps'] == checkpoint['epoch'] * 200,
            'CHECKPOINT_SELECTION_CHANGED')
    for key, field in (('optimizer', 'optimizer_sha256'), ('RNG', 'rng_sha256'), ('sampler', 'sampler_sha256')):
        require(state_sha(checkpoint[key]) == state[field], 'CHECKPOINT_STATE_CHANGED: ' + key)
    if method in ABLATIONS:
        projector = checkpoint['projector']
        require((projector is None) == (method == 'no_disentanglement'), 'PROJECTOR_APPLICABILITY_CHANGED')
        require(state_sha(projector) == state['projector_sha256'] == completion['best_projector_sha256'], 'CHECKPOINT_PROJECTOR_CHANGED')
    else:
        require('projector' not in checkpoint, 'UNEXPECTED_BASELINE_PROJECTOR')
    if method == SETFIT:
        require(state_sha(checkpoint['model']) == state['body_sha256']
                and state_sha(checkpoint['head']) == state['head_sha256'], 'SETFIT_BODY_HEAD_CHANGED')
    if method not in ABLATIONS:
        require(checkpoint['identity'] == completion['identity'], 'CHECKPOINT_IDENTITY_CHANGED')
    return state


def threshold_binding(directory, job, complete, state_sha=None):
    threshold = read(directory / 'thresholds.json')
    artifacts = complete['artifacts']
    analysis = read(directory / 'validation_analysis.json')
    require(threshold['identity'] == identity(job) and threshold['analysis'] == analysis
            and threshold['checkpoint_content_sha256'] == complete['best_model_sha256']
            and threshold['checkpoint_file_sha256'] == artifacts['best.pt']
            and threshold['run_config_sha256'] == artifacts['run_config.json']
            and threshold['validation_logits_sha256'] == artifacts['best_validation_logits.npy']
            and threshold['validation_predictions_sha256'] == artifacts['validation_predictions.csv']
            and threshold['test_exported'] is False, 'THRESHOLD_BINDINGS_CHANGED')
    value = float(analysis['selected_threshold'])
    require(math.isfinite(value) and value >= 0 and analysis['rule_id'] == 'validation_macro_f1_exact_breakpoints_v1'
            and analysis['selection_split'] == 'validation' and analysis['prediction_rule'] == 'p_fake >= threshold'
            and analysis['operating_points']['fixed_0_5']['threshold'] == .5
            and analysis['operating_points']['validation_macro_f1']['threshold'] == value, 'THRESHOLD_RULE_CHANGED')
    return {'selected_epoch': complete['selected_epoch'], 'selected_threshold': value, 'selected_threshold_hex': value.hex(),
            'model_state_sha256': complete['best_model_sha256'], 'projector_state_sha256': complete.get('best_projector_sha256')}


def check_trace(samples, training, method, rows, check):
    import numpy as np
    ordered = [(i, (i - 1) // 200 + 1, (i - 1) % 200 + 1) for i in range(1, STEPS + 1)]
    for name, trace in (('sampling', samples), ('training', training)):
        check('ordered_full_' + name, [(r['optimizer_step'], r['epoch'], r['epoch_step']) for r in trace] == ordered)
    known = {r['sample_id']: r['observed_label'] for r in rows['known_train']}
    observed = {r['sample_id']: r['observed_label'] for r in rows.get('observed_train', rows['known_train'])}
    if method in ABLATIONS:
        check('observed_only_CE', all(len(s['input_sample_ids']) == 32 and s['observed_targets'] == [observed[i] for i in s['input_sample_ids']]
              and all(type(v) is bool for v in s['ce_mask'])
              and s['ce_mask'] == [v >= 0 for v in s['observed_targets']] and s['observed_targets'][:16] == [0] * 16
              and all(v in (-1, 1) for v in s['observed_targets'][16:]) and s['input_order'] == 'winners_then_losers' for s in samples))
        check('exposure_accounting', all(t['input_rows'] == 32 and t['CE_unmasked_rows'] == sum(s['ce_mask'])
              and t['pseudo_rows'] == sum(v == -1 for v in s['observed_targets']) for s, t in zip(samples, training)))
        if method == 'no_preference_loss':
            check('removed_preference_and_RC', all(t['preference'] == 0 and t['RC'] == {'status': 'not_applicable_preference_removed'} for t in training))
        if method == 'no_disentanglement':
            check('removed_orthogonality', all(t['disentanglement'] == 0 for t in training))
        if method == 'no_mining':
            check('no_U_training_pairs', all(s['observed_targets'] == [0]*16+[1]*16 and t['pseudo_rows'] == 0 for s,t in zip(samples,training)))
        if method == 'no_reward_calibration':
            check('no_reward_calibration_alpha_one', all(t['RC']['calibrated'] is False and t['RC']['alpha'] == t['RC']['alpha_inverse'] == 1.0
                  and t['RC']['gradient_norm_parameters'] == 'not_computed' for t in training))
        fields = ('loss', 'ce', 'preference', 'disentanglement', 'gradient_norm_before_clip')
    elif method == PSEUDO:
        check('known_and_masked_U', all(len(s['observed_ids']) == 32 and s['observed_targets'] == [known[i] for i in s['observed_ids']] == [0] * 16 + [1] * 16
              and len(s['unlabeled_ids']) == 16 and all(observed[i] == -1 for i in s['unlabeled_ids'])
              and s['unlabeled_observed_targets'] == [-1] * 16 and len(s['accepted_mask']) == len(s['pseudo_targets']) == 16
              and all(type(v) is bool for v in s['accepted_mask']) and all(v in (0, 1) for v in s['pseudo_targets']) for s in samples))
        check('pseudolabel_ramp_and_denominator', all(s['ramp'] == t['ramp'] == min((i - 1) / 400., 1.)
              and t['unsupervised_denominator'] == 16 and t['input_rows'] == 48 and t['accepted_count'] == sum(s['accepted_mask'])
              for i, (s, t) in enumerate(zip(samples, training), 1)))
        fields = ('loss', 'supervised', 'unsupervised', 'gradient_norm_before_clip')
    else:
        check('known_only_contrastive_pairs', all(len(s['pair_ids']) == len(s['left_sample_ids']) == len(s['right_sample_ids']) == len(s['pair_targets']) == 16
              and s['pair_targets'] == [int(known[a] == known[b]) for a, b in zip(s['left_sample_ids'], s['right_sample_ids'])]
              and s['text_appearances'] == t['text_appearances'] == 32 for s, t in zip(samples, training)))
        fields = ('loss', 'gradient_norm_before_clip')
    check('finite_losses', all(np.isfinite([t[k] for k in fields]).all() for t in training))


def check_replicate(scope, runtime, job, check, state_sha, evaluation):
    import numpy as np
    import torch
    directory, complete = authenticated_run(scope, job)
    method = job['method']
    config, init = read(directory / 'run_config.json'), read(directory / 'initialization.json')
    binding, rows = input_rows(scope, job)
    check('common_budget', config['common'] == runtime['common_config'] and
          (config['common']['epochs'], config['common']['optimizer_steps_per_epoch'], config['common']['total_optimizer_steps']) == (5, 200, 1000))
    check('run_identity', config.get('replicate') == job['replicate'] if method in ABLATIONS else config['identity'] == identity(job))
    context = config['context']
    check('no_early_test', context.get('test_files_opened') == 0 and context.get('hidden_truth_access') is False)
    check('stage_identity', context.get('stage') == Path(scope).name)
    check('grid_identity', context.get('grid_sha256') == file_sha(Path(scope) / 'grid.json'))
    check('optimizer_defaults', init['optimizer_defaults']['lr'] == runtime['common_config']['learning_rate']
          and init['optimizer_defaults']['weight_decay'] == runtime['common_config']['weight_decay'])
    initial = init['state_before_mining' if method in ABLATIONS else 'state_before_training']
    check('initial_budget', initial['optimizer_steps'] == 0)
    if method in ABLATIONS:
        check('frozen_math', config['paper_spec_math'] == runtime['paper_spec_math'])
    if method != SETFIT:
        anchor = runtime['initialization']['by_seed'][str(job['seed'])]
        check('shared_initialization', init['shared_path_sha256'] == anchor['shared_path_sha256'])
        key = 'full_CE_model_sha256' if method == 'no_disentanglement' else 'full_A3_model_sha256'
        expected = anchor['shared_path_sha256'] if method == 'no_disentanglement' else anchor[key]
        check('full_initialization', initial['model_sha256'] == init[key] == expected)
    samples, training = [[json.loads(line) for line in (directory / name).read_bytes().splitlines()]
                         for name in ('sampling_trajectory.jsonl', 'training_trajectory.jsonl')]
    check_trace(samples, training, method, rows, check)
    labels = torch.tensor([r['observed_label'] for r in rows['validation']], dtype=torch.long)
    check('validation_binding', context['validation_sample_ids'] == [r['sample_id'] for r in rows['validation']]
          and context['validation_labels_sha256'] == state_sha(labels))
    metrics = []
    for epoch in range(1, 6):
        logits = np.load(directory / f'epoch_{epoch}_validation_logits.npy', allow_pickle=False)
        metric, state = read(directory / f'epoch_{epoch}_validation.json'), read(directory / f'epoch_{epoch}_state.json')
        check(f'epoch_{epoch}:validation', logits.shape == (len(labels),) and np.isfinite(logits).all()
              and metric == evaluation.operating_metrics(labels.numpy(), evaluation.probabilities(logits), .5))
        check(f'epoch_{epoch}:budget', state['optimizer_steps'] == epoch * 200)
        if method in ABLATIONS:
            mining = read(directory / f'epoch_{epoch}_mining.json')
            projector = torch.load(directory / f'epoch_{epoch}_projector.pt', map_location='cpu', weights_only=True)
            scores = None if method == 'no_mining' else np.load(directory / f'epoch_{epoch}_mining_scores.npy', allow_pickle=False)
            score_file = None if method == 'no_mining' else f'epoch_{epoch}_mining_scores.npy'
            selection_epoch = None if method == 'no_mining' else epoch
            check(f'epoch_{epoch}:P_Q_scores', mining['epoch'] == epoch and mining['source_optimizer_steps'] == (epoch - 1) * 200
                  and mining['variant'] == method and mining['projector_sha256'] == state['projector_sha256'] == state_sha(projector)
                  and mining['Q_sha256'] == state['Q_sha256'] == state_sha(np.sort(np.asarray(mining['selected_ranked_indices'], dtype=np.int64)))
                  and mining['scores_sha256'] == state_sha(scores) and mining['score_file'] == score_file
                  and mining['selection_source_epoch'] == selection_epoch and mining['selection_refreshed'] == (method != 'no_mining')
                  and all(s['Q_sha256'] == mining['Q_sha256'] for s in samples[(epoch - 1) * 200:epoch * 200]))
            check(f'epoch_{epoch}:projection_applicability', (projector is None) == (method == 'no_disentanglement')
                  and mining['projection_source'] == ('not_applicable' if method == 'no_disentanglement' else 'K_union_previous_Q'))
            if method == 'no_mining':
                check(f'epoch_{epoch}:empty_Q_no_U', mining['selected_ranked_indices'] == [] and mining['previous_Q'] == []
                      and mining['selected_count'] == 0 and scores is None
                      and all(s['observed_targets'] == [0]*16+[1]*16 for s in samples[(epoch-1)*200:epoch*200]))
            if method == 'no_disentanglement':
                check(f'epoch_{epoch}:semantic_mining', mining['mining_feature_space'] == 'semantic_h')
        metrics.append(metric)
    selected = max(range(1, 6), key=lambda e: metrics[e - 1]['macro_f1'])
    check('earliest_best_epoch', complete['selected_epoch'] == selected)
    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
    best_state = validate_checkpoint(checkpoint, complete, method, state_sha)
    check('saved_state', best_state == read(directory / f'epoch_{selected}_state.json'))
    saved = read(directory / f'epoch_{selected}_best_saved.json')
    check('checkpoint_save_binding', saved['state'] == best_state and saved['sha256'] == complete['artifacts']['best.pt'])
    del checkpoint
    check('final_state', read(directory / 'final_state.json') == read(directory / 'epoch_5_state.json'))
    restored = np.load(directory / 'best_validation_logits.npy', allow_pickle=False)
    check('restored_validation', np.array_equal(restored, np.load(directory / f'epoch_{selected}_validation_logits.npy', allow_pickle=False)))
    check('validation_threshold_analysis', read(directory / 'validation_analysis.json') == evaluation.validation_analysis(labels.numpy(), restored))
    threshold_binding(directory, job, complete)
    check('threshold_label_binding', read(directory / 'thresholds.json')['validation_labels_sha256'] == state_sha(labels))
    sampling = read(directory / 'sampling_manifest.json')
    check('sampling_seal', sampling['identity'] == identity(job) and sampling['sealed'] is True and sampling['optimizer_steps'] == STEPS
          and sampling['sampling_trajectory_sha256'] == complete['artifacts']['sampling_trajectory.jsonl']
          and sampling['mask_sha256'] == binding['mask_sha256'])
    if method == SETFIT:
        pairs = np.load(directory / 'official_pair_list.npy', allow_pickle=False)
        check('setfit_official_pair_list_binding', pairs.shape == (40 * len(rows['known_train']), 3)
              and sampling['pair_list_sha256'] == complete['artifacts']['official_pair_list.npy'] == init['pair_list_sha256'])
        check('setfit_sampled_pair_ids', all(np.array_equal(pairs[s['pair_ids'], :2], s['pair_original_known_rows'])
              and pairs[s['pair_ids'], 2].tolist() == s['pair_targets'] for s in samples))
    if method not in ABLATIONS:
        access = read(directory / 'file_access_audit.json')
        check('input_access_audit', not access.get('denied_accesses') and access.get('test_files_read', 0) == 0)
    return {'config': config, 'completion': complete, 'binding': binding}


def normalized_config(config):
    value = copy.deepcopy(config)
    value.pop('replicate', None)
    if 'identity' in value:
        value['identity'].pop('replicate', None)
    # Each process is deliberately bound to its own replicate/job/output.
    for key in ('replicate', 'job_id', 'output_relative'):
        value.get('context', {}).pop(key, None)
    if 'identity' in value.get('context', {}):
        value['context']['identity'].pop('replicate', None)
    return value


def equal_pair(directories, method, records, check):
    import numpy as np
    names = ['initialization.json', 'sampling_trajectory.jsonl', 'training_trajectory.jsonl', 'final_state.json', 'validation_analysis.json']
    for epoch in range(1, 6):
        names += [f'epoch_{epoch}_state.json', f'epoch_{epoch}_validation.json']
        if method in ABLATIONS:
            names.append(f'epoch_{epoch}_mining.json')
    if method == SETFIT:
        names.append('official_pair_list.npy')
    for name in names:
        check('exact_equal:' + name, file_sha(directories[0] / name) == file_sha(directories[1] / name))
    maximum = 0.
    for name in [f'epoch_{e}_validation_logits.npy' for e in range(1, 6)] + ['best_validation_logits.npy']:
        a, b = [np.load(d / name, allow_pickle=False) for d in directories]
        valid = a.shape == b.shape and a.size > 0 and np.isfinite(a).all() and np.isfinite(b).all()
        check('exact_logits:' + name, valid and a.dtype == b.dtype and np.array_equal(a, b))
        if not valid:
            maximum = None
        elif maximum is not None:
            maximum = max(maximum, float(np.max(np.abs(a.astype(float) - b.astype(float)))))
    check('same_config_and_inputs', normalized_config(records[0]['config']) == normalized_config(records[1]['config'])
          and records[0]['binding'] == records[1]['binding'])
    for key in ('selected_epoch', 'best_model_sha256') + (('best_projector_sha256',) if method in ABLATIONS else ()):
        check('same_' + key, records[0]['completion'][key] == records[1]['completion'][key])
    return maximum


def run_pair(scope, runtime, configuration_id):
    scope = Path(scope).resolve()
    grid = read(scope / 'grid.json')
    jobs = [j for j in grid['trajectories'] if j['configuration_id'] == configuration_id]
    require(len(jobs) == 2 and {j['replicate'] for j in jobs} == set(REPS), 'EXACT_REPLICATE_PAIR_REQUIRED')
    method = jobs[0]['method']
    method_jobs(grid, method)
    jobs.sort(key=lambda j: j['replicate'])
    pair = safe(scope, 'run_outputs/' + configuration_id)
    require(not (pair / 'pair_gate.json').exists(), 'PAIR_GATE_ALREADY_EXISTS')
    checks, records, bindings = [], [], {}
    maximum, error = None, None
    def check(name, passed):
        checks.append({'name': name, 'passed': bool(passed)})
    try:
        state_sha, evaluation = imports(scope)
        for job in jobs:
            records.append(check_replicate(scope, runtime, job, lambda name, passed: check(job['replicate'] + ':' + name, passed), state_sha, evaluation))
            d = safe(scope, job['output_relative'])
            sidecar_path = pair / ('access_' + job['replicate'] + '.json')
            sidecar = read(sidecar_path)
            access = sidecar['access']
            check(job['replicate'] + ':access_boundary', sidecar['job_id'] == job['job_id']
                  and sidecar['configuration_id'] == configuration_id
                  and sidecar['package_sha256'] == records[-1]['config']['context']['runner_package_sha256']
                  and sidecar['completion_sha256'] == file_sha(d / 'completion.json')
                  and sidecar['test_files_read'] == 0 and sidecar['hidden_truth_read'] is False
                  and access['read_allowlist_enforced'] is True and access['test_files_read'] == 0
                  and not access['denied_accesses'])
            bindings[job['replicate']] = {'completion_sha256': file_sha(d / 'completion.json'),
                'sampling_trajectory_sha256': file_sha(d / 'sampling_trajectory.jsonl'),
                'access_sidecar_sha256': file_sha(sidecar_path)}
        maximum = equal_pair([safe(scope, j['output_relative']) for j in jobs], method, records, check)
    except Exception as exc:
        error = {'type': type(exc).__name__, 'message': str(exc)}
    result = {'status': 'PASS' if checks and all(c['passed'] for c in checks) and maximum == 0. and error is None else 'FAIL',
              'configuration_id': configuration_id, 'method': method, 'grid_sha256': file_sha(scope / 'grid.json'),
              'runtime_sha256': digest(canonical(runtime)), 'full_steps_per_replicate': STEPS,
              'max_abs_validation_logit_diff': maximum, 'checks': checks, 'replicate_bindings': bindings,
              'test_exported': False, 'hidden_U_audit_performed': False, 'error': error}
    write_new(pair / 'pair_gate.json', result)
    require(result['status'] == 'PASS', 'SUPPLEMENT_PAIR_GATE_FAILED: ' + str(error))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--scope', required=True)
    parser.add_argument('--runtime-file', required=True)
    parser.add_argument('--configuration-id', required=True)
    args = parser.parse_args()
    print(json.dumps(run_pair(args.scope, read(args.runtime_file), args.configuration_id)))
