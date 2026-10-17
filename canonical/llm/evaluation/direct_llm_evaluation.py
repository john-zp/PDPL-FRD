"""M4 and fixed-example LLM probability evaluation, with no model training/API."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import sys

import numpy as np

SEEDS = {42, 2024, 2025}
DATASETS = {'amazon_cg_or', 'bfrd_bengali', 'ott_op_spam_corpus', 'difraud_product_reviews'}
EVALUATOR_SHA = 'ee0754d9959f4c80eeededc4c085e3638feea17abaf4e634f34fcc3fb11312cd'
METRICS = ('ap', 'fixed_macro_f1', 'fixed_fake_f1', 'fixed_rrpr',
           'validation_selected_macro_f1', 'validation_selected_fake_f1', 'validation_selected_rrpr')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ref(path):
    path = Path(path).resolve()
    return {'path': str(path), 'sha256': sha(path), 'bytes': path.stat().st_size}


def check(entry):
    path = Path(entry['path'])
    require(path.is_absolute() and sha(path) == entry['sha256']
            and ('bytes' not in entry or path.stat().st_size == entry['bytes']), 'Bound file changed')
    return path


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write((json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode('utf-8'))


def write_csv(path, rows):
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_plan(path):
    plan = read(path)
    require(plan['method'] in ('M4', 'FEW_SHOT') and plan['requested_model'] == 'deepseek-flash', 'Direct scope changed')
    instances = plan['instances']
    keys = {(x['dataset'], x['protocol'], x['example_mask_seed']) for x in instances}
    if plan['method'] == 'M4':
        expected = {(d, 'shared_zero_shot', None) for d in ('ott_op_spam_corpus', 'difraud_product_reviews')}
    else:
        expected = {(d, p, s) for d in DATASETS for p in ('A', 'B') for s in SEEDS}
    require(len(instances) == len(keys) == len(expected) and keys == expected
            and len({x['instance_id'] for x in instances}) == len(instances), 'Incomplete or duplicate direct predictor scope')
    for instance in instances:
        require(instance['prompt_version'] and instance.get('training_seed') is None, 'Prompt identity or seed semantics changed')
        if plan['method'] == 'FEW_SHOT':
            require(instance['example_ids'] and len(instance['example_ids']) == 4
                    and len(set(instance['example_ids'])) == 4 and instance['example_selection_sha256'],
                    'Four frozen observed-label demonstrations required')
    core = Path(plan['frozen_core']).resolve()
    require(sha(core / 'pdpl_frd/canonical_evaluation.py') == EVALUATOR_SHA, 'Historical metric definitions changed')
    sys.path.insert(0, str(core))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    return plan


def prediction(instance, plan, split, expected_threshold_sha=None):
    """Read final API outputs only; no labels, API, repair or calibration."""
    manifest_path = Path(instance[split + '_predictions'])
    result = read(manifest_path)
    require(result['method'] == plan['method'] and result['dataset'] == instance['dataset']
            and result['protocol'] == instance['protocol'] and result['example_mask_seed'] == instance['example_mask_seed']
            and result['split'] == ('valid' if split == 'validation' else 'test') and result['model'] == plan['requested_model']
            and result['prompt_version'] == instance['prompt_version'], 'Final API result identity differs')
    if split == 'test':
        require(result['validation_thresholds_sha256'] == expected_threshold_sha,
                'Test generation was not bound to frozen validation thresholds')
    path = check(result['prediction_npz'])
    with np.load(path, allow_pickle=False) as values:
        require(set(values.files) == {'sample_ids', 'probability', 'valid'}, 'Direct output keys changed')
        ids, scores, valid = [values[k].copy() for k in ('sample_ids', 'probability', 'valid')]
    require(ids.dtype.kind == 'U' and len(ids) == len(set(ids.tolist())) and ids.ndim == 1
            and scores.dtype == np.float64 and scores.shape == ids.shape and valid.shape == ids.shape
            and len(ids) > 0 and np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
            and ((valid == 0) | (valid == 1)).all() and (scores[valid == 0] == .5).all(),
            'Direct probabilities, validity or original missing-output placeholder changed')
    return {'ids': ids.tolist(), 'scores': scores, 'missing': valid == 0,
            'manifest': ref(manifest_path), 'scores_file': ref(path)}


def labels(entry, expected_ids, expected_split):
    import pandas as pd
    path = check(entry)
    require(path.name == ('valid.csv' if expected_split == 'validation' else 'test.csv'), 'Wrong original split')
    frame = pd.read_csv(path, usecols=['sample_id', 'label'])
    require(frame['sample_id'].astype(str).tolist() == expected_ids and frame['label'].isin([0, 1]).all()
            and not frame['sample_id'].duplicated().any(), 'Prediction and label identity differ')
    return frame['label'].to_numpy()


def freeze(plan_path, output):
    plan = load_plan(plan_path)
    output = Path(output)
    require(not (output / 'validation_thresholds.json').exists(), 'Thresholds already frozen')
    require(not (output / 'test_predictions_seal.json').exists(), 'Test already started')
    from frozen_probability_rule import score_domain_analysis
    selected = []
    for instance in plan['instances']:
        require(not Path(instance['test_predictions']).exists(), 'Test predictions precede threshold freeze')
        pred = prediction(instance, plan, 'validation')
        y = labels(instance['validation_input'], pred['ids'], 'validation')
        analysis = score_domain_analysis(y, pred['scores'])
        t = float(analysis['selected_threshold'])
        selected.append({'instance_id': instance['instance_id'], 'selected_threshold': t,
                         'selected_threshold_hex': t.hex(), 'fixed_threshold': .5,
                         'validation_predictions': pred['manifest'], 'validation_scores': pred['scores_file'],
                         'validation_labels': instance['validation_input'], 'rule_id': analysis['rule_id'],
                         'validation_missing_count': int(pred['missing'].sum())})
    write(output / 'validation_thresholds.json', {'status': 'VALIDATION_THRESHOLDS_FROZEN_BEFORE_TEST_GENERATION',
          'method': plan['method'], 'plan': ref(plan_path), 'bindings': selected, 'test_labels_parsed': False,
          'direct_probability_rule': ref(Path(__file__).with_name('frozen_probability_rule.py'))})


def score(plan_path, output):
    plan = load_plan(plan_path)
    output = Path(output)
    require(not (output / 'completion.json').exists(), 'Direct formal metrics already complete')
    frozen_path = output / 'validation_thresholds.json'
    frozen, threshold_sha = read(frozen_path), sha(frozen_path)
    require(frozen['plan'] == ref(plan_path) and frozen['method'] == plan['method']
            and frozen['status'] == 'VALIDATION_THRESHOLDS_FROZEN_BEFORE_TEST_GENERATION', 'Frozen selection changed')
    check(frozen['direct_probability_rule'])
    selected = {x['instance_id']: x for x in frozen['bindings']}
    require(set(selected) == {x['instance_id'] for x in plan['instances']}, 'Frozen instance scope changed')
    predictions = {}
    for instance in plan['instances']:
        binding = selected[instance['instance_id']]
        check(binding['validation_predictions'])
        check(binding['validation_scores'])
        check(binding['validation_labels'])
        require(float.fromhex(binding['selected_threshold_hex']) == binding['selected_threshold'], 'Threshold changed')
        predictions[instance['instance_id']] = prediction(instance, plan, 'test', threshold_sha)
    # This write happens only after every final score vector has been checked and
    # before the first test label load. No test-score feedback affects selection.
    write(output / 'test_predictions_seal.json', {'status': 'ALL_DIRECT_PREDICTIONS_COMPLETE_BEFORE_TEST_LABELS',
          'validation_thresholds_sha256': threshold_sha,
          'files': {key: {k: value[k] for k in ('manifest', 'scores_file')} for key, value in predictions.items()}})
    from pdpl_frd.canonical_evaluation import operating_metrics
    from sklearn.metrics import average_precision_score
    rows = []
    for instance in plan['instances']:
        binding = selected[instance['instance_id']]
        pred = predictions[instance['instance_id']]
        y = labels(instance['test_input'], pred['ids'], 'test')
        t = binding['selected_threshold']
        row = {key: instance[key] for key in ('instance_id', 'dataset', 'protocol', 'example_mask_seed', 'prompt_version')}
        row.update(method=plan['method'], model=plan['requested_model'], training_seed='', training_runs=0,
                   probability_semantics='direct_provider_probability_without_sigmoid',
                   fixed_threshold=.5, validation_selected_threshold=t,
                   validation_selected_threshold_hex=binding['selected_threshold_hex'],
                   ap=float(average_precision_score(y, pred['scores'])), missing_count=int(pred['missing'].sum()),
                   prediction_sha256=pred['scores_file']['sha256'])
        for prefix, threshold in (('fixed', .5), ('validation_selected', t)):
            metrics = operating_metrics(y, pred['scores'], threshold)
            row.update({prefix + '_' + name: metrics[name] for name in ('macro_f1', 'fake_f1', 'rrpr')})
            row.update({prefix + '_' + name: value for name, value in metrics['confusion_matrix'].items()})
        rows.append(row)
    result_path = output / (plan['method'] + '_metrics.csv')
    write_csv(result_path, rows)
    files = [ref(result_path)]
    if plan['method'] == 'FEW_SHOT':
        summary = []
        for dataset in sorted(DATASETS):
            for protocol in ('A', 'B'):
                group = [r for r in rows if r['dataset'] == dataset and r['protocol'] == protocol]
                require(len(group) == 3 and {r['example_mask_seed'] for r in group} == SEEDS, 'Expected 3 fixed example sets')
                item = {'dataset': dataset, 'protocol': protocol, 'method': 'FEW_SHOT', 'n_example_sets': 3,
                        'training_runs': 0, 'dispersion_basis': 'fixed_observed_mask_example_sets_not_training_seeds'}
                for metric in METRICS:
                    values = [r[metric] for r in group]
                    item[metric + '_mean'] = None if None in values else statistics.mean(values)
                    item[metric + '_sample_SD_across_example_sets'] = None if None in values else statistics.stdev(values)
                summary.append(item)
        summary_path = output / 'FEW_SHOT_example_set_summary.csv'
        write_csv(summary_path, summary)
        files.append(ref(summary_path))
    write(output / 'completion.json', {'status': 'COMPLETE', 'method': plan['method'], 'predictors': len(rows),
          'training_runs': 0, 'plan': ref(plan_path), 'files': files,
          'thresholds': ref(frozen_path), 'prediction_seal': ref(output / 'test_predictions_seal.json'),
          'threshold_reselected_on_test': False, 'negative_and_missing_results_retained': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('freeze', 'score'))
    parser.add_argument('--plan', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    (freeze if args.command == 'freeze' else score)(args.plan, args.output)
