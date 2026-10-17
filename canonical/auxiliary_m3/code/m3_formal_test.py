"""Frozen M3 classification path on new datasets, after 12/6 train/repro PASS.

This adapter only changes dataset scope and paths. The six-cue input,
auxiliary head, model, sigmoid and evaluation functions are imported unchanged
from the manifest-bound historical sources. No API or training is implemented.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace


SEEDS = (42, 2024, 2025)
REPS = ('replicate_1', 'replicate_2')
METRICS = ('ap', 'fixed_macro_f1', 'fixed_fake_f1', 'fixed_rrpr',
           'validation_selected_macro_f1', 'validation_selected_fake_f1', 'validation_selected_rrpr')


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def safe(root, relative):
    root = Path(root).resolve()
    require(not Path(relative).is_absolute() and '..' not in Path(relative).parts,
            'Relative artifact path required')
    path = (root / relative).resolve()
    require(path.is_relative_to(root), 'Artifact outside new scope')
    return path


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def write(path, data):
    write_bytes(path, canonical(data))


def ref(root, path):
    return {'path': Path(path).resolve().relative_to(Path(root).resolve()).as_posix(),
            'sha256': sha(path), 'bytes': Path(path).stat().st_size}


def checked(root, entry):
    data = safe(root, entry['path']).read_bytes()
    require(digest(data) == entry['sha256'] and ('bytes' not in entry or len(data) == entry['bytes']),
            'Frozen artifact content changed: ' + entry['path'])
    return data


def sources(stage, contract, full_model=False):
    manifest_path = stage / 'llm_training_grid_manifest.json'
    require(sha(manifest_path) == contract['training_manifest_sha256'], 'Training manifest changed')
    require((stage / 'MANIFEST_SHA256').read_text().strip() == contract['training_manifest_sha256'],
            'Training manifest anchor changed')
    m = read(manifest_path)
    require(m['methods'] == ['M3'] and m['seeds'] == list(SEEDS) and m['protocol'] == 'A'
            and len(m['datasets']) == 2 and len(m['jobs']) == 12 and contract['method'] == 'M3',
            'M3 extension scope changed')
    require(set(contract['test_inputs']) == set(m['datasets']), 'Test dataset scope changed')
    require(m['common_config']['evaluation_batch_size'] == 32 and m['common_config']['max_length'] == 256
            and m['paper_spec_math']['projection_delta'] == .5, 'Historical inference settings changed')
    names = {item['path'] for item in m['immutable_files']}
    require({'code/auxiliary.py', 'frozen_core/pdpl_frd/canonical_evaluation.py',
             'frozen_core/pdpl_frd/canonical_runtime.py', 'frozen_core/pdpl_frd/model.py',
             'frozen_core/pdpl_frd/reproducibility.py'} <= names, 'Frozen scientific sources unbound')
    for item in m['immutable_files']:
        checked(stage, item)
    if full_model:
        for item in m['model_identity']['files']:
            path = Path(m['snapshot']) / item['name']
            require(sha(path) == item['sha256'] and path.stat().st_size == item['bytes'], 'Model identity changed')
    return m


def selection(stage, contract, full_artifacts=False):
    """Bind all trained replicates before the first test-file read."""
    m = sources(stage, contract)
    require(not (stage / 'control/STOP.json').exists() and not (stage / 'RUN_STOP.json').exists(),
            'Training STOP exists')
    receipt = read(stage / 'control/training_complete.json')
    require(receipt['status'] in ('PASS', 'COMPLETE', 'ALL_12_TRAINING_6_REPRO_PASS')
            and receipt['trajectories'] == 12 and receipt['pair_gates'] == 6, 'All 12/6 required before test')
    bindings, evidence = [], [ref(stage, stage / 'control/training_complete.json')]
    expected = {(dataset, seed, 'M3', rep) for dataset in m['datasets'] for seed in SEEDS for rep in REPS}
    require({(j['dataset'], j['seed'], j['method'], j['replicate']) for j in m['jobs']} == expected,
            'Training jobs changed')
    for dataset in m['datasets']:
        for seed in SEEDS:
            pair_jobs = [j for j in m['jobs'] if j['dataset'] == dataset and j['seed'] == seed]
            pair_dir = safe(stage, pair_jobs[0]['output']).parent
            gate_path, seal_path = pair_dir / 'reproducibility_report.json', pair_dir / 'SEAL.json'
            gate, sealed = read(gate_path), read(seal_path)
            require(gate['status'] == 'PASS' and gate['dataset'] == dataset and gate['seed'] == seed
                    and gate['method'] == 'M3' and gate['replicates'] == list(REPS)
                    and gate['expected_steps_per_replicate'] == 1000
                    and gate['max_abs_validation_logit_diff'] == 0 and gate['error'] is None
                    and gate['checks'] and all(item['passed'] for item in gate['checks']),
                    'Exact reproducibility gate failed or changed')
            if full_artifacts:
                for item in sealed['files']:
                    checked(pair_dir, item)
            evidence.extend([ref(stage, gate_path), ref(stage, seal_path)])
            for job in sorted(pair_jobs, key=lambda j: j['replicate']):
                directory = safe(stage, job['output'])
                complete = read(directory / 'completion.json')
                require(complete['identity'] == {k: job[k] for k in ('dataset', 'seed', 'method', 'replicate')}
                        and complete['status'] == 'COMPLETE_REPLICATE_GATE_PENDING'
                        and complete['optimizer_steps'] == 1000 and complete['test_exported'] is False,
                        'Training completion changed')
                for name, expected_sha in complete['artifacts'].items():
                    require(Path(name).name == name, 'Unexpected artifact path')
                    if full_artifacts or name in ('thresholds.json', 'validation_analysis.json', 'initialization.json'):
                        require(sha(directory / name) == expected_sha, 'Training artifact changed')
                access = read(directory / 'file_access_audit.json')
                require(access['boundary_enforced'] is True and access['denied_accesses'] == []
                        and access['test_accesses'] == access['network_requests'] == 0, 'Training boundary failed')
                evidence.append(ref(stage, directory / 'completion.json'))
                if job['replicate'] != 'replicate_1':
                    continue
                threshold = read(directory / 'thresholds.json')
                analysis = read(directory / 'validation_analysis.json')
                value = float(analysis['selected_threshold'])
                require(math.isfinite(value) and threshold['analysis'] == analysis
                        and threshold['rule_id'] == 'validation_macro_f1_exact_breakpoints_v1'
                        and threshold['checkpoint_file_sha256'] == complete['artifacts']['best.pt']
                        and threshold['checkpoint_content_sha256'] == complete['best_model_sha256'],
                        'Validation-selected threshold or checkpoint changed')
                checkpoint = {'path': job['output'] + '/best.pt', 'sha256': complete['artifacts']['best.pt'],
                              'bytes': (directory / 'best.pt').stat().st_size}
                bindings.append({'job': job, 'checkpoint': checkpoint,
                                 'completion': ref(stage, directory / 'completion.json'),
                                 'initialization': ref(stage, directory / 'initialization.json'),
                                 'thresholds': ref(stage, directory / 'thresholds.json'),
                                 'best_global_step': complete['best_global_step'],
                                 'selected_epoch': complete['selected_epoch'],
                                 'model_sha256': complete['best_model_sha256'],
                                 'projector_sha256': complete['best_projector_sha256'],
                                 'selected_threshold': value, 'selected_threshold_hex': value.hex()})
    return {'status': '12_TRAINING_6_REPRO_PASS_SELECTION_SEALED', 'bindings': bindings,
            'training_manifest_sha256': contract['training_manifest_sha256'], 'evidence': evidence,
            'evaluation_contract_sha256': digest(canonical(contract)),
            'test_inputs': contract['test_inputs'], 'test_labels_parsed': False}


def load_selection(stage, contract):
    root = stage / 'formal_test/M3'
    require(not (root / 'STOP.json').exists(), 'Formal test has failed; no automatic retry')
    sealed = read(root / 'selection.json')
    require(sealed == selection(stage, contract), 'Selection binding changed')
    return sealed


def imports(stage):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(stage / 'frozen_core'))
    sys.path.insert(0, str(stage / 'code'))


def bound_test_frame(entry, labels):
    import pandas as pd
    path = Path(entry['path'])
    require(path.is_absolute() and path.name == 'test.csv', 'Explicit original test.csv required')
    raw = path.read_bytes()
    require(digest(raw) == entry['sha256'] and ('bytes' not in entry or len(raw) == entry['bytes']), 'Original test bytes changed')
    columns = ['sample_id', 'review_text'] + (['label'] if labels else [])
    frame = pd.read_csv(io.BytesIO(raw), usecols=columns)
    require(len(frame) == entry['rows'] and not frame['sample_id'].isna().any()
            and not frame['sample_id'].duplicated().any(), 'Original test IDs or count changed')
    if labels:
        require(frame['label'].isin([0, 1]).all(), 'Original test labels changed')
    return frame


def materialize(stage, contract):
    root = stage / 'formal_test/M3'
    load_selection(stage, contract)
    import numpy as np
    manifest_path = stage / 'test_cues_manifest.json'
    cue_manifest = read(manifest_path)
    require(cue_manifest['selection_sha256'] == sha(root / 'selection.json')
            and cue_manifest['requested_model'] == 'deepseek-flash'
            and cue_manifest['prompt_version'] == contract['cue_identity']['prompt_version']
            and cue_manifest['prompt_sha256'] == contract['cue_identity']['prompt_sha256']
            and set(cue_manifest['datasets']) == set(contract['test_inputs']), 'Test cues not bound to frozen selection')
    cue_root = Path(contract['test_cues_root']).resolve()
    datasets = {}
    for dataset, entry in contract['test_inputs'].items():
        frame = bound_test_frame(entry, labels=False)
        path = root / 'inputs' / dataset
        texts = frame['review_text'].fillna('').astype(str).tolist()
        entry_cue = cue_manifest['datasets'][dataset]
        cue_path = Path(entry_cue['path']).resolve()
        require(cue_path.is_relative_to(cue_root) and sha(cue_path) == entry_cue['sha256'], 'Frozen test cue path or bytes changed')
        with np.load(cue_path, allow_pickle=False) as values:
            require(set(values.files) == {'sample_ids', 'cues', 'cue_valid'}, 'Test cue keys changed')
            require(values['sample_ids'].tolist() == frame['sample_id'].astype(str).tolist(), 'Test cue sample order changed')
            cues, valid = values['cues'].copy(), values['cue_valid'].copy()
        require(cues.dtype == np.float32 and cues.shape == (len(frame), 6)
                and valid.dtype == np.float32 and valid.shape == (len(frame),)
                and np.isfinite(cues).all() and ((cues >= 0) & (cues <= 1)).all()
                and ((valid == 0) | (valid == 1)).all() and (cues[valid == 0] == .5).all(),
                'M3 frozen cue definition changed')
        write(path / 'sample_ids.json', frame['sample_id'].astype(str).tolist())
        write(path / 'texts.json', texts)
        array_save(path / 'llm_cues.npy', cues)
        array_save(path / 'cue_valid.npy', valid)
        datasets[dataset] = {key: ref(root, path / filename) for key, filename in
                            [('sample_ids', 'sample_ids.json'), ('texts', 'texts.json'),
                             ('llm_cues', 'llm_cues.npy'), ('cue_valid', 'cue_valid.npy')]}
    write(root / 'inputs.json', {'datasets': datasets, 'labels_parsed': False,
                               'test_cues_manifest_sha256': sha(manifest_path),
                               'selection_sha256': sha(root / 'selection.json')})


def array_save(path, values):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.save(stream, values, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())


def inference_boundary(event, args):
    if event in ('socket.connect', 'socket.connect_ex', 'socket.getaddrinfo', 'socket.bind'):
        raise PermissionError('Network forbidden in M3 inference')
    if event == 'open' and args and isinstance(args[0], (str, bytes, os.PathLike)):
        path = Path(os.fsdecode(args[0]))
        if path.suffix.lower() == '.csv' or any(part in ('.secrets', 'hidden_truth') for part in path.parts):
            raise PermissionError('Raw CSV, hidden truth, and credentials forbidden in inference')


def predict(stage, contract, index):
    import numpy as np
    require(type(index) is int and 0 <= index < 6, 'M3 predictor index outside scope')
    selection_record = load_selection(stage, contract)
    m = sources(stage, contract, full_model=True)
    root = stage / 'formal_test/M3'
    binding = selection_record['bindings'][index]
    job = binding['job']
    intent_path = root / f'predictions/{index:02d}/intent.json'
    write(intent_path, {'checkpoint': binding['checkpoint'], 'job': job,
                        'selection_sha256': sha(root / 'selection.json')})
    inputs = read(root / 'inputs.json')
    require(inputs['selection_sha256'] == sha(root / 'selection.json') and not inputs['labels_parsed'],
            'Test input binding changed')
    data = inputs['datasets'][job['dataset']]
    ids, texts = [json.loads(checked(root, data[key])) for key in ('sample_ids', 'texts')]
    features = np.load(io.BytesIO(checked(root, data['llm_cues'])), allow_pickle=False)
    cue_valid = np.load(io.BytesIO(checked(root, data['cue_valid'])), allow_pickle=False)
    require(features.dtype == np.float32 and features.shape == (len(ids), 6) and len(texts) == len(ids)
            and np.isfinite(features).all() and ((features >= 0) & (features <= 1)).all()
            and cue_valid.dtype == np.float32 and cue_valid.shape == (len(ids),)
            and ((cue_valid == 0) | (cue_valid == 1)).all()
            and (features[cue_valid == 0] == .5).all(), 'M3 feature shape or value changed')
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
                       'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}.items():
        os.environ[key] = value
    for package, version in contract['library_versions'].items():
        require(importlib.metadata.version(package) == version, 'Historical runtime changed: ' + package)
    imports(stage)
    sys.addaudithook(inference_boundary)
    import torch
    from transformers import AutoTokenizer
    from pdpl_frd import canonical_runtime
    from pdpl_frd.reproducibility import state_sha256
    from pdpl_frd.canonical_evaluation import probabilities
    from auxiliary import AuxiliaryLogitHead
    canonical_runtime.configure(job['seed'])
    require(torch.cuda.is_available() and torch.cuda.get_device_name(0) == 'NVIDIA GeForce RTX 5090'
            and torch.get_default_dtype() == torch.float32, 'Frozen GPU or dtype unavailable')
    path = safe(stage, binding['checkpoint']['path'])
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
        require(h.hexdigest() == binding['checkpoint']['sha256'] and before.st_size == binding['checkpoint']['bytes'],
                'Frozen checkpoint changed')
        stream.seek(0)
        checkpoint = torch.load(stream, map_location='cpu', weights_only=False)
        after = os.fstat(stream.fileno())
        require((before.st_ino, before.st_mtime_ns, before.st_size) ==
                (after.st_ino, after.st_mtime_ns, after.st_size), 'Checkpoint changed while read')
    require(state_sha256(checkpoint['model']) == binding['model_sha256']
            and state_sha256(checkpoint['projector']) == binding['projector_sha256']
            and checkpoint['epoch'] == binding['selected_epoch']
            and checkpoint['state']['optimizer_steps'] == binding['best_global_step'], 'Checkpoint content changed')
    model = canonical_runtime.make_transformer_model(m['snapshot'], m['common_config'], job['seed'])
    model.side_head = AuxiliaryLogitHead('M3', job['seed'])
    initial = json.loads(checked(stage, binding['initialization']))
    require(state_sha256(model.state_dict()) == initial['full_model_sha256'], 'Auxiliary initialization changed')
    model.load_state_dict(checkpoint['model'], strict=True)
    require(state_sha256(model.state_dict()) == binding['model_sha256'], 'Restored model changed')
    projector = checkpoint['projector']
    del checkpoint
    model.eval().requires_grad_(False)
    model.to('cuda:0')
    # TokenizedView ignores these placeholder labels; no true test labels are loaded.
    view = SimpleNamespace(sample_ids=tuple(ids), texts=tuple(texts), observed_labels=tuple([-1] * len(ids)))
    tokens = canonical_runtime.TokenizedView(view, AutoTokenizer.from_pretrained(m['snapshot'], local_files_only=True), 256)
    result = []
    with torch.no_grad():
        for start in range(0, len(ids), 32):
            stop = min(start + 32, len(ids))
            batch = tokens.batch(np.arange(start, stop), 'cuda:0')
            core = model(batch, projector=projector, projection_residual=.5)['fake_logit']
            cues = torch.tensor(features[start:stop], dtype=torch.float32, device='cuda:0')
            valid = torch.tensor(cue_valid[start:stop], dtype=torch.float32, device='cuda:0')
            logits = model.side_head.augment(core, cues, valid)
            require(logits.dtype == torch.float32 and logits.shape == (stop - start,), 'Inference shape or dtype changed')
            result.append(logits.detach().cpu().numpy())
    logits = np.concatenate(result)
    scores = probabilities(logits)
    threshold = float.fromhex(binding['selected_threshold_hex'])
    require(threshold == binding['selected_threshold'], 'Frozen threshold changed')
    out = intent_path.parent
    artifacts = {'sample_ids': data['sample_ids']}
    for name, values in {'raw_logits': logits, 'probabilities': scores,
                         'fixed_predictions': (scores >= .5).astype(np.uint8),
                         'selected_predictions': (scores >= threshold).astype(np.uint8)}.items():
        array_save(out / (name + '.npy'), values)
        artifacts[name] = ref(root, out / (name + '.npy'))
    write(out / 'completion.json', {'job': job, 'checkpoint': binding['checkpoint'], 'artifacts': artifacts,
          'selection_sha256': sha(root / 'selection.json'), 'inputs_sha256': sha(root / 'inputs.json'),
          'intent_sha256': sha(intent_path), 'labels_parsed': False, 'metrics_computed': False})


def prediction_seal(stage, contract):
    root = stage / 'formal_test/M3'
    selected = load_selection(stage, contract)
    entries = []
    for index, binding in enumerate(selected['bindings']):
        path = root / f'predictions/{index:02d}/completion.json'
        complete = read(path)
        require(complete['job'] == binding['job'] and complete['checkpoint'] == binding['checkpoint']
                and complete['selection_sha256'] == sha(root / 'selection.json')
                and complete['inputs_sha256'] == sha(root / 'inputs.json')
                and complete['intent_sha256'] == sha(path.with_name('intent.json'))
                and not complete['labels_parsed'] and not complete['metrics_computed'], 'Prediction binding changed')
        for item in complete['artifacts'].values():
            checked(root, item)
        entries.append(ref(root, path))
    return {'status': 'ALL_6_PREDICTIONS_COMPLETE_BEFORE_LABELS', 'predictions': entries,
            'selection_sha256': sha(root / 'selection.json'), 'labels_parsed': False}


def csv_bytes(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def aggregate(rows):
    result = []
    for dataset in sorted({r['dataset'] for r in rows}):
        group = [r for r in rows if r['dataset'] == dataset]
        require(len(group) == 3 and {r['seed'] for r in group} == set(SEEDS)
                and all(r['replicate'] == 'replicate_1' for r in group), 'Mean/SD requires 3 primary seeds')
        item = {'dataset': dataset, 'protocol': 'A', 'method': 'M3', 'n_seeds': 3, 'sd_ddof': 1}
        for metric in METRICS:
            values = [row[metric] for row in group]
            item[metric + '_mean'] = None if None in values else statistics.mean(values)
            item[metric + '_sample_SD'] = None if None in values else statistics.stdev(values)
        result.append(item)
    return result


def score(stage, contract):
    import numpy as np
    root = stage / 'formal_test/M3'
    require(read(root / 'predictions_seal.json') == prediction_seal(stage, contract), 'All predictions required before labels')
    imports(stage)
    from pdpl_frd.canonical_evaluation import operating_metrics, probabilities
    from sklearn.metrics import average_precision_score
    selected = load_selection(stage, contract)
    frames = {dataset: bound_test_frame(entry, labels=True) for dataset, entry in contract['test_inputs'].items()}
    rows = []
    for index, binding in enumerate(selected['bindings']):
        job = binding['job']
        frame = frames[job['dataset']]
        artifacts = read(root / f'predictions/{index:02d}/completion.json')['artifacts']
        ids = json.loads(checked(root, artifacts['sample_ids']))
        require(ids == frame['sample_id'].astype(str).tolist(), 'Prediction/label sample order changed')
        arrays = {key: np.load(io.BytesIO(checked(root, value)), allow_pickle=False)
                  for key, value in artifacts.items() if key != 'sample_ids'}
        scores = probabilities(arrays['raw_logits'])
        threshold = float.fromhex(binding['selected_threshold_hex'])
        require(np.array_equal(scores, arrays['probabilities'])
                and np.array_equal(scores >= .5, arrays['fixed_predictions'])
                and np.array_equal(scores >= threshold, arrays['selected_predictions']), 'Prediction arrays changed')
        labels = frame['label'].to_numpy()
        item = {k: job[k] for k in ('dataset', 'seed', 'method', 'replicate')}
        item.update(protocol='A', fixed_threshold=.5, validation_selected_threshold=threshold,
                    validation_selected_threshold_hex=threshold.hex(), ap=float(average_precision_score(labels, scores)),
                    checkpoint_sha256=binding['checkpoint']['sha256'])
        for prefix, t in [('fixed', .5), ('validation_selected', threshold)]:
            values = operating_metrics(labels, scores, t)
            for metric in ('macro_f1', 'fake_f1', 'rrpr'):
                item[prefix + '_' + metric] = values[metric]
            for key, value in values['confusion_matrix'].items():
                item[prefix + '_' + key] = value
        rows.append(item)
    require(len(rows) == 6, 'Six predictors required')
    final = stage / 'final_results'
    write_bytes(final / 'M3_per_seed_metrics.csv', csv_bytes(rows, list(rows[0])))
    means = aggregate(rows)
    write_bytes(final / 'M3_mean_sd.csv', csv_bytes(means, list(means[0])))
    write(final / 'M3_completion.json', {'status': 'COMPLETE', 'method': 'M3', 'training_trajectories': 12,
          'reproducibility_pairs': 6, 'test_predictors': 6, 'replicate_2_role': 'engineering_reproducibility_only',
          'prediction_seal': ref(stage, root / 'predictions_seal.json'),
          'files': [ref(stage, final / name) for name in ('M3_per_seed_metrics.csv', 'M3_mean_sd.csv')],
          'checkpoint_reselected': False, 'threshold_reselected': False, 'AP_once_per_score_vector': True})


def seal(stage, contract):
    root = stage / 'formal_test/M3'
    require(not root.exists(), 'Formal test already attempted; will not repeat')
    selected = selection(stage, contract, full_artifacts=True)
    write(root / 'selection.json', selected)


def run(stage, contract):
    root = stage / 'formal_test/M3'
    if not root.exists():
        seal(stage, contract)
    load_selection(stage, contract)
    write(root / 'run.intent.json', {'selection_sha256': sha(root / 'selection.json'), 'predictors': 6})
    try:
        materialize(stage, contract)
        for index in range(6):
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), 'predict', '--stage', str(stage),
                            '--contract', str(stage / 'evaluation_contract.json'), '--index', str(index)], check=True)
        write(root / 'predictions_seal.json', prediction_seal(stage, contract))
        score(stage, contract)
        write(root / 'run.completion.json', {'status': 'COMPLETE', 'predictors': 6,
                                           'metrics': ref(stage, stage / 'final_results/M3_completion.json')})
    except Exception as exc:
        write(root / 'STOP.json', {'status': 'FAILED_NO_AUTOMATIC_RETRY', 'type': type(exc).__name__, 'message': str(exc)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['seal', 'run', 'predict'])
    parser.add_argument('--stage', required=True)
    parser.add_argument('--contract', required=True)
    parser.add_argument('--index', type=int)
    args = parser.parse_args()
    stage = Path(args.stage).resolve()
    contract_path = Path(args.contract).resolve()
    require(contract_path == stage / 'evaluation_contract.json', 'Frozen contract path required')
    contract = read(contract_path)
    function = {'seal': seal, 'run': run, 'predict': predict}[args.command]
    function(stage, contract, *([args.index] if args.command == 'predict' else []))
