"""Method-wide supplementary test gate: seal 48/24, predict once, then score.

Importing this file is inert. Test labels are parsed only after all 24 fixed
replicate-1 predictor exports have been authenticated and sealed. No selection,
optimizer, training, or automatic retry is provided. Retrospective Protocol-B
candidate diagnostics open bound training truth only after prediction/metrics.
"""
import argparse
import importlib.metadata
import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from supplement_repro import (ABLATIONS, DATASETS, METHODS, PSEUDO, REPS, SETFIT,
    authenticated_run, canonical, checked, digest, file_sha, identity, imports,
    method_jobs, read, ref, require, safe, threshold_binding, validate_checkpoint, write_new)


def output_root(scope, method):
    require(method in METHODS, 'METHOD_OUTSIDE_SCOPE')
    return safe(scope, 'formal_test/' + method)


def evidence_for_method(scope, runtime, method, full_artifacts=False):
    scope = Path(scope).resolve()
    grid = read(scope / 'grid.json')
    jobs = method_jobs(grid, method)
    grid_sha, runtime_sha = file_sha(scope / 'grid.json'), digest(canonical(runtime))
    evidence, bindings = [], []
    configurations = sorted({j['configuration_id'] for j in jobs})
    require(len(configurations) == 24 and not (scope / 'RUN_STOP.json').exists(), 'METHOD_GRID_OR_GLOBAL_STOP')
    for cid in configurations:
        pair = safe(scope, 'run_outputs/' + cid)
        gate_path = pair / 'pair_gate.json'
        gate = read(gate_path)
        require(gate['status'] == 'PASS' and gate['configuration_id'] == cid and gate['method'] == method
                and gate['grid_sha256'] == grid_sha and gate['runtime_sha256'] == runtime_sha
                and gate['full_steps_per_replicate'] == 1000 and gate['max_abs_validation_logit_diff'] == 0
                and gate['checks'] and all(c['passed'] is True for c in gate['checks']) and gate.get('error') is None
                and gate['test_exported'] is False and gate['hidden_U_audit_performed'] is False
                and set(gate['replicate_bindings']) == set(REPS), 'FULL_PASS_PAIR_GATE_REQUIRED')
        evidence.append(ref(scope, gate_path))
        for rep in REPS:
            job = next(j for j in jobs if j['configuration_id'] == cid and j['replicate'] == rep)
            directory = safe(scope, job['output_relative'])
            if full_artifacts:
                directory, complete = authenticated_run(scope, job)
            else:
                complete = read(directory / 'completion.json')
            cr = ref(scope, directory / 'completion.json')
            sidecar = ref(scope, pair / ('access_' + rep + '.json'))
            rb = gate['replicate_bindings'][rep]
            require(rb['completion_sha256'] == cr['sha256'] and rb['access_sidecar_sha256'] == sidecar['sha256']
                    and rb['sampling_trajectory_sha256'] == complete['artifacts']['sampling_trajectory.jsonl']
                    and complete['identity'] == identity(job) and complete['optimizer_steps'] == 1000
                    and complete['test_exported'] is False, 'POST_GATE_TRAINING_CHANGED')
            evidence.extend((cr, sidecar))
            if rep == 'replicate_1':
                require(file_sha(directory / 'thresholds.json') == complete['artifacts']['thresholds.json']
                        and file_sha(directory / 'validation_analysis.json') == complete['artifacts']['validation_analysis.json'],
                        'POST_GATE_THRESHOLD_CHANGED')
                bound = threshold_binding(directory, job, complete)
                checkpoint = {'path': job['output_relative'] + '/best.pt', 'sha256': complete['artifacts']['best.pt'],
                              'bytes': (directory / 'best.pt').stat().st_size}
                bindings.append({'job': job, **bound, 'checkpoint': checkpoint, 'completion': cr,
                                 'thresholds': ref(scope, directory / 'thresholds.json'), 'pair_gate': ref(scope, gate_path)})
    require(len(evidence) == 120 and len(bindings) == 24, 'METHOD_SELECTION_INCOMPLETE')
    return {'status': 'ALL_48_TRAINED_24_REPRO_PASS_24_CHECKPOINTS_THRESHOLDS_SEALED',
            'method': method, 'grid_sha256': grid_sha, 'runtime_sha256': runtime_sha,
            'trajectories': 48, 'pair_gates': 24, 'primary_replicate': 'replicate_1',
            'bindings': bindings, 'evidence': evidence, 'test_inputs': runtime['test_inputs'],
            'test_files_read': 0, 'test_labels_parsed': False}


def seal_method(scope, runtime, method):
    root = output_root(scope, method)
    require(not root.exists(), 'METHOD_TEST_STAGE_ALREADY_EXISTS_NO_RESEAL')
    require(set(runtime['test_inputs']) == set(DATASETS), 'FOUR_BOUND_TEST_INPUTS_REQUIRED')
    seal = evidence_for_method(scope, runtime, method, full_artifacts=True)
    write_new(root / 'training_selection_seal.json', seal)
    return seal


def load_seal(scope, runtime, method):
    root = output_root(scope, method)
    require(not (root / 'STOP.json').exists(), 'TEST_STOP_NO_RETRY')
    sealed = read(root / 'training_selection_seal.json')
    current = evidence_for_method(scope, runtime, method)
    require(sealed == current, 'METHOD_SELECTION_SEAL_CHANGED')
    return sealed


def claim(root, name, intent):
    require(not (root / (name + '.completion.json')).exists(), 'COMPLETED_ATTEMPT_NO_RETRY')
    write_new(root / (name + '.intent.json'), intent)


def array_write(root, relative, value):
    import numpy as np
    path = safe(root, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.save(stream, value, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    return ref(root, path)


def test_frame(scope, runtime, method, dataset, labels=False):
    """Authenticate immutable CSV bytes; inference never parses the label column."""
    import pandas as pd
    require(dataset in DATASETS, 'TEST_DATASET_OUTSIDE_SCOPE')
    if labels:
        verify_predictions(scope, runtime, method)
    else:
        load_seal(scope, runtime, method)
    entry = runtime['test_inputs'][dataset]
    path = Path(entry['path'])
    require(path.is_absolute() and path.name == 'test.csv', 'EXPLICIT_BOUND_TEST_PATH_REQUIRED')
    data = path.read_bytes()
    require(digest(data) == entry['sha256'] and ('bytes' not in entry or len(data) == entry['bytes']), 'TEST_SOURCE_CHANGED')
    columns = ['sample_id', 'review_text'] + (['label'] if labels else [])
    frame = pd.read_csv(io.BytesIO(data), usecols=columns)
    require(len(frame) > 0 and ('rows' not in entry or len(frame) == entry['rows'])
            and not frame['sample_id'].isna().any() and not frame['sample_id'].duplicated().any(), 'TEST_ROW_IDENTITY_INVALID')
    if labels:
        require(frame['label'].isin([0, 1]).all(), 'TEST_LABELS_NOT_BINARY')
    return frame


def materialize(scope, runtime, method):
    root = output_root(scope, method)
    load_seal(scope, runtime, method)
    claim(root, 'inputs', {'seal_sha256': file_sha(root / 'training_selection_seal.json'), 'labels_parsed': False})
    datasets = {}
    for dataset in DATASETS:
        frame = test_frame(scope, runtime, method, dataset)
        ids_path, texts_path = root / 'inputs' / dataset / 'sample_ids.json', root / 'inputs' / dataset / 'texts.json'
        write_new(ids_path, frame['sample_id'].astype(str).tolist())
        write_new(texts_path, frame['review_text'].fillna('').astype(str).tolist())
        datasets[dataset] = {'sample_ids': ref(root, ids_path), 'texts': ref(root, texts_path), 'rows': len(frame),
                             'source_sha256': runtime['test_inputs'][dataset]['sha256']}
    write_new(root / 'inputs.completion.json', {'datasets': datasets, 'labels_parsed': False,
              'seal_sha256': file_sha(root / 'training_selection_seal.json'), 'intent_sha256': file_sha(root / 'inputs.intent.json')})


def frozen_environment(scope, runtime, seed):
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                       'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
                       'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}.items():
        os.environ[key] = value
    for name, version in runtime['library_versions'].items():
        require(importlib.metadata.version(name) == version, 'DEPENDENCY_CHANGED: ' + name)
    imports(scope)
    sys.path.insert(0, str(Path(scope).resolve() / 'src/runtime'))
    import torch
    from pdpl_frd.canonical_runtime import configure
    from pdpl_frd.reproducibility import execution_settings
    configure(seed)
    require(torch.cuda.is_available() and torch.get_default_dtype() == torch.float32
            and execution_settings() == runtime['environment']['execution_settings'], 'GPU_EXECUTION_PROFILE_CHANGED')
    return torch


def checkpoint_load(scope, binding, torch):
    """Hash and deserialize the same descriptor, avoiding a path-swap interval."""
    import hashlib
    path = safe(scope, binding['checkpoint']['path'])
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
        require(h.hexdigest() == binding['checkpoint']['sha256'] and before.st_size == binding['checkpoint']['bytes'], 'CHECKPOINT_BYTES_CHANGED')
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
        after = os.fstat(stream.fileno())
        require((before.st_ino, before.st_size, before.st_mtime_ns) == (after.st_ino, after.st_size, after.st_mtime_ns),
                'CHECKPOINT_CHANGED_DURING_READ')
    return checkpoint


def predictor(scope, runtime, binding, checkpoint, view):
    from pdpl_frd import canonical_runtime, canonical_ce_runtime, model as frozen_model
    from pdpl_frd.reproducibility import state_sha256
    method, common, seed = binding['job']['method'], runtime['common_config'], binding['job']['seed']
    snapshot = runtime['labse_snapshot'] if method == SETFIT else runtime['model_snapshot']
    model_files = runtime['labse_model_files'] if method == SETFIT else runtime['environment']['model_cache']['files']
    for entry in model_files:
        path = Path(snapshot) / entry['name']
        require(file_sha(path) == entry['sha256'], 'PRETRAINED_MODEL_CHANGED: ' + entry['name'])
    complete = read(safe(scope, binding['completion']['path']))
    validate_checkpoint(checkpoint, complete, method, state_sha256)
    if method == SETFIT:
        from setfit_engine import make_setfit_body, head_logits
        from baseline_runtime import SetFitTokenizedView
        model = make_setfit_body(snapshot, seed)
        model.load_state_dict(checkpoint['model'], strict=True)
        head = checkpoint['head']
        require(state_sha256({'body': model.state_dict(), 'head': head}) == binding['model_state_sha256'], 'RESTORED_SETFIT_CHANGED')
        tokens = SetFitTokenizedView(view, model)
        forward = lambda batch: model(batch)['sentence_embedding']
        finish = lambda values: head_logits(values, head)
    else:
        from transformers import AutoTokenizer
        if method == PSEUDO:
            model = canonical_ce_runtime.SharedCEModel(lambda: frozen_model.TransformerTextEncoder(str(snapshot), local_files_only=True),
                        common['hidden_dim'], common['dropout'], seed)
        else:
            from mechanism_engine import make_model
            model = make_model(snapshot, common, seed, method)
        model.load_state_dict(checkpoint['model'], strict=True)
        require(state_sha256(model.state_dict()) == binding['model_state_sha256'], 'RESTORED_MODEL_CHANGED')
        tokens = canonical_runtime.TokenizedView(view, AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True), common['max_length'])
        projector = checkpoint.get('projector')
        forward = model if method == PSEUDO else lambda batch: model(batch, projector=projector,
                    projection_residual=runtime['paper_spec_math']['projection_delta'])['fake_logit']
        finish = lambda values: values
    model.eval().requires_grad_(False)
    model.to('cuda:0')
    return model, tokens, forward, finish


def predict_one(scope, runtime, method, index):
    import numpy as np
    import json
    seal = load_seal(scope, runtime, method)
    require(type(index) is int and 0 <= index < 24, 'PREDICTOR_INDEX_OUTSIDE_SCOPE')
    binding = seal['bindings'][index]
    root = output_root(scope, method)
    seal_sha = file_sha(root / 'training_selection_seal.json')
    queue = read(root / 'run.intent.json')
    require(queue['seal_sha256'] == seal_sha, 'TEST_RUN_INTENT_CHANGED')
    inputs = read(root / 'inputs.completion.json')
    require(inputs['seal_sha256'] == seal_sha and inputs['labels_parsed'] is False
            and inputs['intent_sha256'] == file_sha(root / 'inputs.intent.json'), 'TEST_INPUT_SEAL_CHANGED')
    item = inputs['datasets'][binding['job']['dataset']]
    ids, texts = [json.loads(checked(root, item[key])) for key in ('sample_ids', 'texts')]
    require(len(ids) == len(texts) == item['rows'] and len(ids) == len(set(ids))
            and item['source_sha256'] == runtime['test_inputs'][binding['job']['dataset']]['sha256'], 'TEST_INPUT_IDENTITY_CHANGED')
    intent = {'job_id': binding['job']['job_id'], 'checkpoint': binding['checkpoint'], 'seal_sha256': seal_sha,
              'input_seal_sha256': file_sha(root / 'inputs.completion.json'), 'labels_parsed': False}
    name = f'attempts/{index:02d}'
    claim(root, name, intent)
    torch = frozen_environment(scope, runtime, binding['job']['seed'])
    from pdpl_frd.canonical_evaluation import probabilities
    from pdpl_frd.reproducibility import state_sha256
    # Placeholder labels are never consulted by inference; true labels remain unopened.
    view = SimpleNamespace(sample_ids=tuple(ids), texts=tuple(texts), observed_labels=tuple([-1] * len(ids)))
    checkpoint = checkpoint_load(scope, binding, torch)
    model, tokens, forward, finish = predictor(scope, runtime, binding, checkpoint, view)
    del checkpoint
    values = []
    size = runtime['common_config']['evaluation_batch_size']
    with torch.no_grad():
        for start in range(0, len(ids), size):
            batch_name = f'forwards/{index:02d}/{start:06d}'
            claim(root, batch_name, {'predictor_intent_sha256': file_sha(root / (name + '.intent.json')),
                  'first_row': start, 'last_row_exclusive': min(start + size, len(ids))})
            value = forward(tokens.batch(np.arange(start, min(start + size, len(ids))), 'cuda:0'))
            require(value.dtype == torch.float32, 'FORWARD_PRECISION_CHANGED')
            values.append(value.detach().cpu().numpy())
            write_new(root / (batch_name + '.completion.json'), {'output_content_sha256': state_sha256(values[-1]),
                      'intent_sha256': file_sha(root / (batch_name + '.intent.json'))})
    logits = finish(np.concatenate(values))
    require(logits.shape == (len(ids),) and np.isfinite(logits).all(), 'INVALID_TEST_LOGITS')
    scores = probabilities(logits)
    artifacts = {'sample_ids': item['sample_ids']}
    for key, array in {'raw_logits': logits, 'probabilities': scores, 'fixed_predictions': (scores >= .5).astype(np.uint8),
                       'selected_predictions': (scores >= float.fromhex(binding['selected_threshold_hex'])).astype(np.uint8)}.items():
        artifacts[key] = array_write(root, f'predictions/{index:02d}/{key}.npy', array)
    write_new(root / (name + '.completion.json'), {**intent, 'status': 'PREDICTIONS_COMPLETE_NO_LABELS',
              'intent_sha256': file_sha(root / (name + '.intent.json')), 'artifacts': artifacts,
              'metrics_computed': False, 'optimizer_instantiated': False})


def prediction_evidence(scope, runtime, method):
    root, entries = output_root(scope, method), []
    seal = load_seal(scope, runtime, method)
    for index, binding in enumerate(seal['bindings']):
        name = f'attempts/{index:02d}'
        intent, receipt = read(root / (name + '.intent.json')), read(root / (name + '.completion.json'))
        require(receipt['status'] == 'PREDICTIONS_COMPLETE_NO_LABELS' and receipt['labels_parsed'] is False
                and receipt['metrics_computed'] is False and receipt['optimizer_instantiated'] is False
                and receipt['job_id'] == binding['job']['job_id'] and receipt['checkpoint'] == binding['checkpoint']
                and receipt['seal_sha256'] == file_sha(root / 'training_selection_seal.json')
                and receipt['input_seal_sha256'] == file_sha(root / 'inputs.completion.json')
                and receipt['intent_sha256'] == file_sha(root / (name + '.intent.json'))
                and all(receipt[k] == v for k, v in intent.items()), 'PREDICTION_RECEIPT_CHANGED')
        require(set(receipt['artifacts']) == {'sample_ids', 'raw_logits', 'probabilities', 'fixed_predictions', 'selected_predictions'},
                'PREDICTION_ARTIFACTS_INCOMPLETE')
        for entry in receipt['artifacts'].values():
            checked(root, entry)
            entries.append(entry)
        entries.append(ref(root, root / (name + '.completion.json')))
    return {'status': 'ALL_24_PREDICTIONS_SEALED_BEFORE_LABELS', 'method': method, 'predictors': 24,
            'seal_sha256': file_sha(root / 'training_selection_seal.json'), 'entries': entries,
            'test_labels_parsed': False}


def verify_predictions(scope, runtime, method):
    root = output_root(scope, method)
    current = prediction_evidence(scope, runtime, method)
    require(read(root / 'all_predictions_seal.json') == current, 'PREDICTION_SEAL_CHANGED')
    return load_seal(scope, runtime, method)


def metrics(scope, runtime, method):
    import json
    import numpy as np
    seal = verify_predictions(scope, runtime, method)
    root = output_root(scope, method)
    claim(root, 'metrics', {'prediction_seal_sha256': file_sha(root / 'all_predictions_seal.json')})
    imports(scope)
    from pdpl_frd import canonical_evaluation as evaluator
    from sklearn.metrics import average_precision_score
    frames = {dataset: test_frame(scope, runtime, method, dataset, labels=True) for dataset in DATASETS}
    rows = []
    for index, binding in enumerate(seal['bindings']):
        artifacts = read(root / f'attempts/{index:02d}.completion.json')['artifacts']
        ids = json.loads(checked(root, artifacts['sample_ids']))
        frame = frames[binding['job']['dataset']]
        require(ids == frame['sample_id'].astype(str).tolist(), 'TEST_LABEL_ORDER_CHANGED')
        arrays = {key: np.load(io.BytesIO(checked(root, artifacts[key])), allow_pickle=False)
                  for key in ('raw_logits', 'probabilities', 'fixed_predictions', 'selected_predictions')}
        scores = evaluator.probabilities(arrays['raw_logits'])
        threshold = float.fromhex(binding['selected_threshold_hex'])
        require(np.array_equal(scores, arrays['probabilities']) and np.array_equal(scores >= .5, arrays['fixed_predictions'])
                and np.array_equal(scores >= threshold, arrays['selected_predictions']), 'SEALED_PREDICTIONS_CHANGED')
        labels = frame['label'].to_numpy()
        rows.append({'identity': binding['job'], 'checkpoint': binding['checkpoint'], 'selected_threshold_hex': binding['selected_threshold_hex'],
                     'ap': float(average_precision_score(labels, scores)),
                     'operating_points': {'fixed_0_5': evaluator.operating_metrics(labels, scores, .5),
                        'validation_macro_f1': evaluator.operating_metrics(labels, scores, threshold)}})
    result = {'status': 'COMPLETE', 'method': method, 'predictors': 24, 'rows': rows,
              'prediction_seal_sha256': file_sha(root / 'all_predictions_seal.json'), 'AP_once_per_score_vector': True,
              'threshold_reselected': False, 'checkpoint_reselected': False}
    write_new(root / 'metrics.completion.json', result)
    return result


def candidate_diagnostics(record, truth_by_index, previous_selected, method):
    """Historical epoch diagnostic counts, with the authorized static-Q capacity.

    Counting definitions are copied from targeted_core_rerun_20261011's
    frozen_diagnostics. Static-Q retains the first normal selection; its count
    is floor(3*|U|/50) in every epoch, while all other variants retain the
    original floor(3*epoch*|U|/50) invariant. No scores or candidates are revised.
    """
    require(method in ABLATIONS, 'CANDIDATE_DIAGNOSTICS_REQUIRE_ABLATION')
    epoch = record['epoch']
    ranked = record['selected_ranked_indices']
    require(type(epoch) is int and 1 <= epoch <= 5 and record['variant'] == method,
            'DIAGNOSTIC_EPOCH_OR_VARIANT_CHANGED')
    require(len(ranked) == len(set(ranked)) and all(type(i) is int and i in truth_by_index for i in ranked)
            and record['selected_count'] == len(ranked), 'Q_MUST_BE_UNIQUE_SUBSET_OF_MIXED_U')
    selected = set(ranked)
    require(record['selected_sample_ids'] == [truth_by_index[i]['sample_id'] for i in sorted(selected)],
            'Q_ORIGINAL_INDEX_AND_SAMPLE_ID_DIFFER')
    source_epoch = 1 if method == 'static_q' else epoch
    require(record['source_optimizer_steps'] == (epoch - 1) * 200
            and len(selected) == (3 * source_epoch * len(truth_by_index)) // 50
            and record['selection_source_epoch'] == source_epoch
            and record['selection_refreshed'] == (method != 'static_q' or epoch == 1), 'CANDIDATE_CAPACITY_OR_SOURCE_CHANGED')
    require(record['previous_Q'] == sorted(previous_selected), 'PREVIOUS_Q_CHANGED')
    if method == 'static_q' and epoch > 1:
        require(selected == previous_selected, 'STATIC_Q_CHANGED_AFTER_FIRST_ROUND')
    fake = sum(truth_by_index[i]['hidden_label'] == 1 for i in selected)
    genuine = len(selected) - fake
    fake_u = sum(row['hidden_label'] == 1 for row in truth_by_index.values())
    genuine_u = len(truth_by_index) - fake_u
    reasons = {}
    def divide(numerator, denominator, name):
        if denominator == 0:
            reasons[name] = 'zero_denominator'
            return None
        return numerator / denominator
    if epoch == 1:
        overlap = None
        reasons['selected_set_jaccard'] = 'first_epoch_has_no_previous_selection'
    else:
        overlap = divide(len(selected & previous_selected), len(selected | previous_selected), 'selected_set_jaccard')
    row = {'epoch': epoch, 'source_optimizer_steps': record['source_optimizer_steps'],
        'selected_sample_ids_sha256': digest(canonical(record['selected_sample_ids'])),
        'selected_pseudo_fake_count': len(selected), 'selected_fake_count': fake, 'selected_genuine_count': genuine,
        'hidden_fake_U_count': fake_u, 'hidden_genuine_U_count': genuine_u,
        'pseudo_fake_precision': divide(fake, len(selected), 'pseudo_fake_precision'),
        'pseudo_fake_recall': divide(fake, fake_u, 'pseudo_fake_recall'),
        'genuine_contamination_rate': divide(genuine, len(selected), 'genuine_contamination_rate'),
        'hidden_genuine_selection_rate': divide(genuine, genuine_u, 'hidden_genuine_selection_rate'),
        'selected_set_jaccard': overlap, 'selected_retained_count': len(selected & previous_selected),
        'selected_new_count': len(selected - previous_selected), 'selected_dropped_count': len(previous_selected - selected),
        'zero_denominator_reasons': reasons}
    return row, selected


def run_diagnostics(scope, runtime, method):
    import json
    root = output_root(scope, method)
    seal = verify_predictions(scope, runtime, method)
    metric_path = root / 'metrics.completion.json'
    completed = read(metric_path)
    require(completed['status'] == 'COMPLETE' and completed['method'] == method
            and completed['predictors'] == len(completed['rows']) == 24
            and completed['prediction_seal_sha256'] == file_sha(root / 'all_predictions_seal.json'),
            'COMPLETE_METRICS_REQUIRED_BEFORE_HIDDEN_TRAINING_TRUTH')
    claim(root, 'diagnostics', {'selection_seal_sha256': file_sha(root / 'training_selection_seal.json'),
                              'metrics_completion_sha256': file_sha(metric_path)})
    results, frames = [], {}
    if method in ABLATIONS:
        import pandas as pd
        require(set(runtime['diagnostic_inputs']) == set(DATASETS), 'FOUR_BOUND_DIAGNOSTIC_INPUTS_REQUIRED')
        for dataset in DATASETS:
            entry = runtime['diagnostic_inputs'][dataset]
            path = Path(entry['path'])
            require(path.is_absolute() and path.name == 'train.csv', 'EXPLICIT_TRAINING_DIAGNOSTIC_PATH_REQUIRED')
            raw = path.read_bytes()
            require(digest(raw) == entry['sha256'] and ('bytes' not in entry or len(raw) == entry['bytes']), 'DIAGNOSTIC_SOURCE_CHANGED')
            frame = pd.read_csv(io.BytesIO(raw), usecols=['sample_id', 'label'])
            require(len(frame) > 0 and ('rows' not in entry or len(frame) == entry['rows'])
                    and not frame['sample_id'].isna().any() and not frame['sample_id'].duplicated().any()
                    and frame['label'].isin([0, 1]).all(), 'DIAGNOSTIC_TRAINING_ROWS_INVALID')
            frames[dataset] = frame
    for binding in seal['bindings']:
        job = binding['job']
        if method not in ABLATIONS:
            results.append({'job': job, 'diagnostics': 'not_applicable_no_candidate_Q'})
            continue
        if job['protocol'] != 'B':
            results.append({'job': job, 'diagnostics': 'not_applicable_protocol_B_diagnostics_only'})
            continue
        inputs = json.loads(checked(scope, job['input_manifest']))
        mask = json.loads(checked(scope, inputs['files']['mask']))
        require((mask['dataset'], mask['line'], mask['seed']) == (job['dataset'], 'B', job['seed']), 'DIAGNOSTIC_MASK_IDENTITY_CHANGED')
        frame = frames[job['dataset']]
        indices = mask['U']['indices']
        require(all(type(i) is int and 0 <= i < len(frame) for i in indices) and indices == sorted(set(indices)), 'DIAGNOSTIC_U_INDICES_INVALID')
        ids = [str(frame.iloc[i]['sample_id']) for i in indices]
        require(ids == mask['U']['sample_ids'], 'TRAINING_TRUTH_MASK_ALIGNMENT')
        truth = {i: {'sample_id': sid, 'hidden_label': int(frame.iloc[i]['label'])} for i, sid in zip(indices, ids)}
        completion = json.loads(checked(scope, binding['completion']))
        previous, rounds, mining_evidence = set(), [], []
        for epoch in range(1, 6):
            name = f'epoch_{epoch}_mining.json'
            path = safe(scope, job['output_relative']) / name
            require(file_sha(path) == completion['artifacts'][name], 'COMPLETION_BOUND_MINING_CHANGED')
            row, previous = candidate_diagnostics(read(path), truth, previous, method)
            rounds.append(row)
            mining_evidence.append(ref(scope, path))
        results.append({'job': job, 'rounds': rounds, 'training_pool_only': True,
                        'mask': inputs['files']['mask'], 'mining_evidence': mining_evidence,
                        'training_source_sha256': runtime['diagnostic_inputs'][job['dataset']]['sha256']})
    if method in ABLATIONS:
        require(sum('rounds' in row for row in results) == 12, 'ALL_12_PROTOCOL_B_CONFIGURATIONS_REQUIRED')
    result = {'status': 'COMPLETE', 'method': method, 'results': results,
              'training_selection_seal_sha256': file_sha(root / 'training_selection_seal.json'),
              'prediction_seal_sha256': file_sha(root / 'all_predictions_seal.json'),
              'metrics_completion_sha256': file_sha(metric_path), 'feedback_to_training': False,
              'test_labels_used': False, 'checkpoint_or_threshold_changed': False,
              'definition': {'scope': 'Protocol B training U, replicate_1 only, after method test metrics are complete',
                  'candidate_capacity': 'static_q: floor(3*|U|/50); other ablations: floor(3*epoch*|U|/50)',
                  'historical_counting_source': 'targeted_core_rerun_20261011/test_runtime/frozen_diagnostics.py',
                  'historical_counting_source_sha256': '9ae87051a02e7abccc05615cfc642b7a73b2a85c491d9715e29ac6f2854a644f',
                  'static_q_capacity_adaptation': True, 'undefined_ratios': 'null with zero_denominator_reasons'}}
    write_new(root / 'diagnostics.completion.json', result)
    return result


def run_method(scope, runtime, method):
    scope = Path(scope).resolve()
    root = output_root(scope, method)
    require(digest(canonical(read(scope / 'runtime.json'))) == digest(canonical(runtime)), 'DEPLOYED_RUNTIME_CHANGED')
    if not root.exists():
        seal_method(scope, runtime, method)
    load_seal(scope, runtime, method)
    claim(root, 'run', {'seal_sha256': file_sha(root / 'training_selection_seal.json'), 'predictors': 24, 'resume_partial': False})
    try:
        materialize(scope, runtime, method)
        for index in range(24):
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'predict', '--scope', str(scope),
                            '--runtime-file', str(scope / 'runtime.json'), '--method', method, '--index', str(index)], check=True)
        write_new(root / 'all_predictions_seal.json', prediction_evidence(scope, runtime, method))
        result = metrics(scope, runtime, method)
        run_diagnostics(scope, runtime, method)
        write_new(root / 'run.completion.json', {'status': 'COMPLETE', 'method': method,
                  'predictors': 24, 'metrics': ref(root, root / 'metrics.completion.json'),
                  'diagnostics': ref(root, root / 'diagnostics.completion.json')})
        return result
    except Exception as exc:
        write_new(root / 'STOP.json', {'status': 'FAILED_NO_AUTOMATIC_RETRY', 'type': type(exc).__name__, 'message': str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('seal', 'run', 'predict', 'metrics', 'diagnostics'))
    parser.add_argument('--scope', required=True)
    parser.add_argument('--runtime-file', required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    runtime = read(args.runtime_file)
    if args.command == 'predict':
        predict_one(args.scope, runtime, args.method, args.index)
    else:
        function = {'seal': seal_method, 'run': run_method, 'metrics': metrics, 'diagnostics': run_diagnostics}[args.command]
        function(args.scope, runtime, args.method)
