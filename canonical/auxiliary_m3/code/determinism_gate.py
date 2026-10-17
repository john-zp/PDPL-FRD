"""Full-budget M2/M3 reproducibility and integrity gate; no model inference.

Validation is inspected internally solely to verify the frozen checkpoint and
threshold rules. The written/returned report contains engineering checks only,
never metric values, selected thresholds, best steps or comparative performance.
"""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch

import stage_io as io
from auxiliary import AuxiliaryLogitHead, PARAMETER_COUNTS
from pdpl_frd.canonical_evaluation import operating_metrics, probabilities, validation_analysis
from pdpl_frd.canonical_math import candidate_count
from pdpl_frd.reproducibility import state_sha256

REPLICATES = ('replicate_1', 'replicate_2')
STATE_FIELDS = ('model_sha256', 'optimizer_sha256', 'rng_sha256', 'sampler_sha256',
                'projector_sha256', 'Q_sha256', 'optimizer_steps')


def require(condition, code):
    if not condition:
        raise ValueError(code)


def _path(stage, relative):
    p = stage / relative
    require(not Path(relative).is_absolute() and '..' not in Path(relative).parts and
            p.resolve().is_relative_to(stage.resolve()) and not p.is_symlink(), 'GATE_PATH_OUTSIDE_STAGE')
    return p


def _required_files():
    names = {'run_config.json', 'initialization.json', 'sampling_trajectory.jsonl',
             'training_trajectory.jsonl', 'final_state.json', 'validation_analysis.json',
             'thresholds.json', 'validation_predictions.csv', 'best_validation_logits.npy', 'best.pt'}
    for epoch in range(1, 6):
        names.update({f'epoch_{epoch}_state.json', f'epoch_{epoch}_validation.json',
            f'epoch_{epoch}_validation_logits.npy', f'epoch_{epoch}_mining.json',
            f'epoch_{epoch}_mining_scores.npy', f'epoch_{epoch}_projector.pt'})
    return names


def _trace(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def _verify_optional_seal(directory, check, prefix):
    path = directory / 'SEAL.json'
    if not path.exists():
        return
    seal = io.read(path)
    entries = seal['files']
    actual = {p.name for p in directory.iterdir() if p.is_file() and p.name != 'SEAL.json'}
    check(prefix + ':run_seal_inventory', len(entries) == len({e['path'] for e in entries}) and
          {e['path'] for e in entries} == actual)
    for item in entries:
        require(Path(item['path']).name == item['path'], 'NONLOCAL_RUN_SEAL_PATH')
        check(prefix + ':run_seal:' + item['path'], io.sha(directory / item['path']) == item['sha256'] and
              (directory / item['path']).stat().st_size == item['bytes'])


def _replicate(stage, m, job, train, valid, mask, check, manifest_sha):
    directory = _path(stage, job['output'])
    rep = job['replicate']; prefix = rep
    identity = {k: job[k] for k in ('dataset', 'seed', 'method', 'replicate')}
    config, complete, init = [io.read(directory / f) for f in ('run_config.json', 'completion.json', 'initialization.json')]
    context = config['context']; common = m['common_config']; math_config = m['paper_spec_math']
    check(prefix + ':identity', complete['identity'] == identity and config['replicate'] == rep and
          context['identity'] == {k: identity[k] for k in ('dataset', 'seed', 'method')})
    check(prefix + ':complete_full_budget_no_test', complete['status'] == 'COMPLETE_REPLICATE_GATE_PENDING' and
          complete['optimizer_steps'] == 1000 and complete['test_exported'] is False)
    check(prefix + ':frozen_configuration', config['common'] == common and config['paper_spec_math'] == math_config and
          (common['epochs'], common['optimizer_steps_per_epoch'], common['total_optimizer_steps']) == (5, 200, 1000) and
          common['pairs_per_step'] == 16 and common['ce_input_rows_per_step'] == 32 and
          common['optimizer'] == 'AdamW' and common['learning_rate'] == 2e-5 and common['weight_decay'] == .01 and
          common['max_grad_norm'] == 1 and common['supervised_warmup_steps'] == 0 and
          common['added_scheduler'] is False and common['q_fusion'] is False)
    check(prefix + ':frozen_cache_and_runtime_binding', context['manifest_sha256'] == manifest_sha and
          context['cache_identity'] == m['cache_identity'] and context['line'] == 'A' and
          context['method_specification_frozen_core_parameters_jointly_trained'] is True)
    prepared = m['prepared'][job['dataset']]
    check(prefix + ':prepared_data_and_features', context['data'] == prepared['provenance'][str(job['seed'])] and
          context['feature_file_sha256'] == io.sha(_path(stage, prepared['feature_file'])))
    artifacts = complete['artifacts']
    actual = {p.name for p in directory.iterdir() if p.is_file()}
    check(prefix + ':required_artifacts', _required_files() <= set(artifacts))
    check(prefix + ':complete_artifact_inventory', actual - {'completion.json', 'file_access_audit.json', 'SEAL.json'} == set(artifacts))
    check(prefix + ':no_failure_or_test_artifact', not any('failure' in name.lower() or 'test' in name.lower() for name in actual))
    for name, expected in artifacts.items():
        require(Path(name).name == name and not (directory / name).is_symlink(), 'NONLOCAL_RUN_ARTIFACT')
        check(prefix + ':artifact_integrity:' + name, io.sha(directory / name) == expected)
    boundary = io.read(directory / 'file_access_audit.json')
    check(prefix + ':runtime_boundary', boundary['boundary_enforced'] is True and
          boundary['test_accesses'] == boundary['network_requests'] == 0 and boundary['denied_accesses'] == [])
    _verify_optional_seal(directory, check, prefix)
    reference = m['m1_bindings'][job['dataset'] + '/' + str(job['seed'])]['initialization']
    check(prefix + ':shared_and_private_M1_initialization', all(init['core'][key] == reference[key] for key in
          ('shared_path_sha256', 'private_pdpl_sha256', 'full_A3_model_sha256')))
    core_protocol = init['core']['protocol']
    check(prefix + ':forked_shared_private_protocol', core_protocol['shared_seed'] == job['seed'] and
          core_protocol['private_fake_seed'] == job['seed'] and core_protocol['private_rng_isolated'] is True and
          core_protocol['training_rng_restored_after_construction'] is True)
    expected_head = AuxiliaryLogitHead(job['method'], job['seed'])
    check(prefix + ':frozen_auxiliary_initialization', init['method'] == job['method'] and
          init['side_head_seed'] == job['seed'] and init['rng_restored'] is True and
          init['side_head_parameter_count'] == PARAMETER_COUNTS[job['method']] and
          init['side_head_protocol'] == expected_head.initialization_protocol and
          init['side_head_sha256'] == state_sha256(expected_head.state_dict()))
    check(prefix + ':initial_state', init['state_before_mining']['optimizer_steps'] == 0 and
          init['state_before_mining']['model_sha256'] == init['full_model_sha256'] and
          init['supervised_warmup'] == 'not_applicable' and
          init['optimizer_defaults']['lr'] == common['learning_rate'] and
          init['optimizer_defaults']['weight_decay'] == common['weight_decay'])
    sample_rows = _trace(directory / 'sampling_trajectory.jsonl')
    training_rows = _trace(directory / 'training_trajectory.jsonl')
    expected_steps = [(i, (i - 1) // 200 + 1, (i - 1) % 200 + 1) for i in range(1, 1001)]
    for name, rows in [('sampling', sample_rows), ('loss_RC', training_rows)]:
        check(prefix + ':ordered_full_1000_step_' + name, len(rows) == 1000 and
              [(r['optimizer_step'], r['epoch'], r['epoch_step']) for r in rows] == expected_steps)
    train_ids, train_labels = train['sample_ids'], train['observed_labels']
    labels_by_id = dict(zip(train_ids, train_labels))
    R = np.flatnonzero(np.asarray(train_labels) == 0).astype(np.int64)
    K = np.flatnonzero(np.asarray(train_labels) == 1).astype(np.int64)
    U = np.flatnonzero(np.asarray(train_labels) == -1).astype(np.int64)
    check(prefix + ':train_known_mask_binding', mask['line'] == 'A' and mask['dataset'] == job['dataset'] and
          mask['seed'] == job['seed'] and all(np.array_equal(np.asarray(mask[name]['indices']), values)
                                               for name, values in [('R', R), ('K', K), ('U', U)]))
    check(prefix + ':observed_only_CE_masks', all(
        len(row['input_sample_ids']) == len(row['observed_targets']) == len(row['ce_mask']) == 32 and
        row['observed_targets'] == [labels_by_id[sid] for sid in row['input_sample_ids']] and
        all(type(v) is bool for v in row['ce_mask']) and
        row['ce_mask'] == [v >= 0 for v in row['observed_targets']] and
        row['observed_targets'][:16] == [0] * 16 and all(v in (-1, 1) for v in row['observed_targets'][16:]) and
        row['input_order'] == 'winners_then_losers' and
        len(row['winner_indices']) == len(row['loser_indices']) == 16 and
        row['input_sample_ids'] == [train_ids[i] for i in row['winner_indices'] + row['loser_indices']]
        for row in sample_rows))
    numeric_loss_fields = ('loss', 'ce', 'preference', 'disentanglement', 'gradient_norm_before_clip')
    numeric_rc_fields = ('d_w', 'd_l', 'sw_norm', 'sl_norm', 'r', 'r_star', 'alpha', 'alpha_inverse', 'epsilon')
    check(prefix + ':finite_losses_and_RC', all(np.isfinite([r[k] for k in numeric_loss_fields] +
          [r['RC'][k] for k in numeric_rc_fields]).all() for r in training_rows))
    check(prefix + ':RC_classifier_parameter_contract', all(r['RC']['gradient_norm_parameters'] == 'classifier_head' and
          r['RC']['epsilon'] == 1e-12 and r['RC']['calibrated'] is True and r['RC']['ema'] is False and
          r['RC']['alpha_clipping'] is False for r in training_rows))
    check(prefix + ':exposure_and_loss_accounting', len(sample_rows) == len(training_rows) and all(
          record['input_rows'] == 32 and record['CE_unmasked_rows'] == sum(sample['ce_mask']) and
          record['pseudo_rows'] == sum(y < 0 for y in sample['observed_targets']) and
          np.isclose(record['loss'], math_config['lambda_ce'] * record['ce'] +
                     math_config['lambda_pref'] * record['preference'] + math_config['lambda_dis'] * record['disentanglement'],
                     rtol=2e-6, atol=2e-6)
          for sample, record in zip(sample_rows, training_rows)))
    labels = torch.tensor(valid['observed_labels'], dtype=torch.long)
    check(prefix + ':validation_identity', context['validation_sample_ids'] == valid['sample_ids'] and
          context['validation_labels_sha256'] == state_sha256(labels))
    metrics, logits_by_epoch, states, previous_q = [], [], [], np.empty(0, dtype=np.int64)
    for epoch in range(1, 6):
        logits = np.load(directory / f'epoch_{epoch}_validation_logits.npy', allow_pickle=False)
        require(logits.shape == (len(valid['sample_ids']),) and np.isfinite(logits).all(), 'INVALID_EPOCH_LOGITS')
        metric = io.read(directory / f'epoch_{epoch}_validation.json')
        state = io.read(directory / f'epoch_{epoch}_state.json')
        mining = io.read(directory / f'epoch_{epoch}_mining.json')
        projector = torch.load(directory / f'epoch_{epoch}_projector.pt', map_location='cpu', weights_only=True)
        scores = np.load(directory / f'epoch_{epoch}_mining_scores.npy', allow_pickle=False)
        q = np.sort(np.asarray(mining['selected_ranked_indices'], dtype=np.int64))
        check(prefix + f':round_{epoch}_validation_and_budget', metric == operating_metrics(labels.numpy(), probabilities(logits), .5) and
              state['optimizer_steps'] == epoch * 200 and set(state) == set(STATE_FIELDS))
        check(prefix + f':round_{epoch}_P_Q_scores', mining['epoch'] == epoch and
              mining['source_optimizer_steps'] == (epoch - 1) * 200 and
              mining['projection_source'] == 'K_union_previous_Q' and mining['hidden_truth_diagnostics'] == 'not_accessed' and
              mining['projector_sha256'] == state['projector_sha256'] == state_sha256(projector) and
              mining['Q_sha256'] == state['Q_sha256'] == state_sha256(q) and
              mining['scores_sha256'] == state_sha256(scores) and np.isfinite(scores).all() and scores.shape == U.shape and
              mining['unlabeled_indices_sha256'] == state_sha256(U))
        reference_indices = np.union1d(K, previous_q)
        check(prefix + f':round_{epoch}_previous_Q_and_exact_cosine_quota',
              np.array_equal(np.asarray(mining['previous_Q'], dtype=np.int64), previous_q) and
              np.array_equal(np.asarray(mining['reference_indices']), reference_indices) and
              mining['reference_sample_ids'] == [train_ids[i] for i in reference_indices] and
              mining['selected_count'] == len(q) == candidate_count(epoch, len(U), 5) and
              len(np.unique(q)) == len(q) and set(q.tolist()) <= set(U.tolist()) and
              mining['selected_sample_ids'] == [train_ids[i] for i in q] and
              mining['selected_ranked_indices'] == U[np.lexsort((U, -scores))[:len(q)]].tolist())
        allowed_losers = set(np.union1d(K, q).tolist())
        check(prefix + f':round_{epoch}_sampling_and_pseudo_CE_exclusion', all(
              s['Q_sha256'] == mining['Q_sha256'] and set(s['winner_indices']) <= set(R.tolist()) and
              set(s['loser_indices']) <= allowed_losers and
              all(y == -1 and not ce for i, y, ce in zip(s['winner_indices'] + s['loser_indices'],
                  s['observed_targets'], s['ce_mask']) if i in set(q.tolist()))
              for s in sample_rows[(epoch - 1) * 200:epoch * 200]))
        metrics.append(metric); logits_by_epoch.append(logits); states.append(state); previous_q = q
    # Frozen earliest tie rule; do not put selected or metric values in the report.
    selected = max(range(1, 6), key=lambda e: metrics[e - 1]['macro_f1'])
    check(prefix + ':checkpoint_earliest_fixed_half_selection', complete['selected_epoch'] == selected and
          complete['best_global_step'] == selected * 200)
    improvements, running = [], -1.0
    for epoch, metric in enumerate(metrics, 1):
        if metric['macro_f1'] > running:
            improvements.append(epoch); running = metric['macro_f1']
    check(prefix + ':only_strict_improvement_save_markers',
          {f'epoch_{e}_best_saved.json' for e in improvements} == {p.name for p in directory.glob('epoch_*_best_saved.json')})
    for epoch in improvements:
        check(prefix + f':round_{epoch}_saved_state_binding',
              io.read(directory / f'epoch_{epoch}_best_saved.json')['state'] == states[epoch - 1])
    checkpoint = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
    best_state = states[selected - 1]
    check(prefix + ':checkpoint_best_content_identity', checkpoint['epoch'] == selected and checkpoint['state'] == best_state and
          io.read(directory / f'epoch_{selected}_best_saved.json')['sha256'] == io.sha(directory / 'best.pt') and
          complete['best_model_sha256'] == best_state['model_sha256'] and
          complete['best_projector_sha256'] == best_state['projector_sha256'])
    for key, field in [('model', 'model_sha256'), ('optimizer', 'optimizer_sha256'), ('sampler', 'sampler_sha256'),
                       ('RNG', 'rng_sha256'), ('projector', 'projector_sha256')]:
        check(prefix + ':checkpoint_content:' + key, state_sha256(checkpoint[key]) == best_state[field])
    side_state = {k.removeprefix('side_head.'): v for k, v in checkpoint['model'].items() if k.startswith('side_head.')}
    check(prefix + ':checkpoint_auxiliary_topology', set(side_state) == set(expected_head.state_dict()) and
          all(side_state[k].shape == expected_head.state_dict()[k].shape for k in side_state) and
          sum(t.numel() for t in side_state.values()) == PARAMETER_COUNTS[job['method']])
    del checkpoint
    check(prefix + ':final_state_full_budget', io.read(directory / 'final_state.json') == states[-1])
    restored = np.load(directory / 'best_validation_logits.npy', allow_pickle=False)
    check(prefix + ':restored_best_logits', np.array_equal(restored, logits_by_epoch[selected - 1]))
    analysis = io.read(directory / 'validation_analysis.json')
    check(prefix + ':frozen_threshold_and_AP_analysis', analysis == validation_analysis(labels.numpy(), restored))
    threshold = io.read(directory / 'thresholds.json')
    check(prefix + ':threshold_artifact_bindings', threshold['analysis'] == analysis and
          threshold['rule_id'] == 'validation_macro_f1_exact_breakpoints_v1' and threshold['test_exported'] is False and
          threshold['checkpoint_content_sha256'] == complete['best_model_sha256'] and
          threshold['checkpoint_file_sha256'] == io.sha(directory / 'best.pt') and
          threshold['validation_logits_sha256'] == io.sha(directory / 'best_validation_logits.npy') and
          threshold['validation_predictions_sha256'] == io.sha(directory / 'validation_predictions.csv'))
    with (directory / 'validation_predictions.csv').open(newline='', encoding='utf-8') as stream:
        exported = list(csv.DictReader(stream))
    probs = probabilities(restored)
    check(prefix + ':validation_prediction_alignment', len(exported) == len(valid['sample_ids']) and all(
          row['sample_id'] == sid and row['split'] == 'validation' and int(row['label']) == y and
          float(row['logit']) == float(logit) and float(row['probability']) == float(prob) and
          int(row['prediction_fixed_0_5']) == int(prob >= .5) and
          int(row['prediction_validation_macro_f1']) == int(prob >= analysis['selected_threshold'])
          for row, sid, y, logit, prob in zip(exported, valid['sample_ids'], valid['observed_labels'], restored, probs)))
    return {'config': config, 'initialization': init, 'completion': complete, 'directory': directory,
            'logits': logits_by_epoch + [restored]}


def _equal_pair(records, check):
    normalized = []
    for record in records:
        config = copy.deepcopy(record['config']); config.pop('replicate'); normalized.append(config)
    check('pair:identical_configuration_environment_cache_and_tokenization', normalized[0] == normalized[1])
    names = ['initialization.json', 'sampling_trajectory.jsonl', 'training_trajectory.jsonl',
             'final_state.json', 'validation_analysis.json', 'validation_predictions.csv']
    for epoch in range(1, 6):
        names += [f'epoch_{epoch}_state.json', f'epoch_{epoch}_validation.json', f'epoch_{epoch}_mining.json',
                  f'epoch_{epoch}_mining_scores.npy']
    for name in names:
        check('pair:exact_equal:' + name, io.sha(records[0]['directory'] / name) == io.sha(records[1]['directory'] / name))
    maximum = 0.0
    for index, (first, second) in enumerate(zip(records[0]['logits'], records[1]['logits']), 1):
        valid = first.shape == second.shape and np.isfinite(first).all() and np.isfinite(second).all()
        check(f'pair:exact_validation_logits_vector_{index}', valid and np.array_equal(first, second))
        if not valid: return None
        maximum = max(maximum, float(np.max(np.abs(first.astype(np.float64) - second.astype(np.float64)))))
    for field in ('selected_epoch', 'best_global_step', 'best_model_sha256', 'best_projector_sha256'):
        check('pair:identical_' + field, records[0]['completion'][field] == records[1]['completion'][field])
    return maximum


def compare_pair(stage, m, dataset, seed, method):
    stage = Path(stage)
    require(dataset in ('amazon_cg_or', 'bfrd_bengali') and seed in (42, 2024, 2025) and
            method in ('M2', 'M3'), 'GATE_SCOPE_OUTSIDE_FROZEN_GRID')
    jobs = [job for job in m['jobs'] if (job['dataset'], job['seed'], job['method']) == (dataset, seed, method)]
    require(len(jobs) == 2 and {j['replicate'] for j in jobs} == set(REPLICATES), 'GATE_REPLICATE_SCOPE_INVALID')
    jobs.sort(key=lambda j: j['replicate'])
    dirs = [_path(stage, job['output']) for job in jobs]
    require(dirs[0].parent == dirs[1].parent and all(d.is_dir() and d.name == r for d, r in zip(dirs, REPLICATES)),
            'GATE_PAIR_LOCATION_INVALID')
    pair = dirs[0].parent
    require(not (pair / 'reproducibility_report.json').exists(), 'GATE_REPORT_ALREADY_EXISTS')
    checks, maximum, error = [], None, None
    check = lambda name, passed: checks.append({'check': name, 'passed': bool(passed)})
    try:
        require(io.read(stage / 'llm_training_grid_manifest.json') == m, 'GATE_MANIFEST_CONTENT_MISMATCH')
        manifest_sha = io.sha(stage / 'llm_training_grid_manifest.json')
        require((stage / 'MANIFEST_SHA256').read_text().strip() == manifest_sha, 'GATE_MANIFEST_ANCHOR_MISMATCH')
        io.verify_entries(stage, m['immutable_files'])
        prepared = m['prepared'][dataset]
        train = io.read(_path(stage, prepared['train_views'][str(seed)]))
        valid = io.read(_path(stage, prepared['validation_view']))
        mask = io.read(_path(stage, prepared['masks'][str(seed)]))
        records = [_replicate(stage, m, job, train, valid, mask, check, manifest_sha) for job in jobs]
        maximum = _equal_pair(records, check)
        check('pair:maximum_validation_logit_difference_zero', maximum == 0.0)
    except Exception as exc:
        # Exception prose may contain numeric data; expose the exception type only.
        error = {'type': type(exc).__name__, 'code': 'ENGINEERING_GATE_EXCEPTION'}
        check('gate_exception', False)
    result = {'status': 'PASS' if checks and all(c['passed'] for c in checks) and error is None else 'FAIL',
        'stage': 'llm_validation_training_r1_20260921', 'dataset': dataset, 'seed': seed, 'method': method,
        'replicates': list(REPLICATES), 'expected_steps_per_replicate': 1000, 'expected_epochs': 5,
        'checks': checks, 'check_count': len(checks), 'max_abs_validation_logit_diff': maximum, 'error': error,
        'validation_only': True, 'test_exported': False, 'performance_values_disclosed': False,
        'replicate_selection': 'replicate_1_prespecified', 'replicate_2_role': 'determinism_only',
        'allowed_next_action': 'STOP_ON_ENGINEERING_FAILURE_OTHERWISE_CONTINUE_FROZEN_GRID'}
    io.once(pair / 'reproducibility_report.json', result)
    return result
