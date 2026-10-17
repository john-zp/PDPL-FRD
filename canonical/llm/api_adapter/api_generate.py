"""Fixed Flash first-pass generation; persists final scores, never usage or raw prose.

The small SQLite result cache also records an in-flight bit so a process crash
cannot silently resend an uncertain request. It is not a request/response log.
"""
import argparse
import csv
import hashlib
import http.client
import importlib.util
import io
import json
import os
from pathlib import Path
import sqlite3
import ssl
import uuid
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
MODEL = 'deepseek-flash'
ENDPOINT = 'https://api.deepseek.com/responses'
CUE_KEYS = ['deception_likelihood', 'genericness', 'experiential_specificity',
            'promotional_tone', 'template_repetition', 'internal_inconsistency']
PROMPT_VERSION = {'M3': 'inherited_cue_r1', 'M4': 'inherited_zero_shot_r1',
                  'FEW_SHOT': 'fewshot_system_v1'}
IDENTITY = {'provider': 'DeepSeek', 'requested_model': MODEL, 'endpoint': ENDPOINT,
            'historical_documented_mapping': 'DeepSeek-V4.1-Flash',
            'dynamic_alias_version_drift_accepted': True,
            'same_immutable_weights_across_batches_claimed': False,
            'immutable_provider_snapshot_guarantee': 'NOT AVAILABLE',
            'post_development_extension': True}


class GenerationStop(RuntimeError):
    pass


def require(condition, code):
    if not condition:
        raise GenerationStop(code)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(Path(path).read_bytes())


def write_exact(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, 'EXISTING_OUTPUT_DIFFERS')
        return
    temporary = path.with_name(path.name+'.pending-'+uuid.uuid4().hex)
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            require(path.read_bytes() == data, 'EXISTING_OUTPUT_DIFFERS')
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path, value):
    write_exact(path, canonical(value)+b'\n')


def aggregate_progress(root, phase, current_job, completed_rows, total_rows, status):
    """One replaceable aggregate snapshot, without request IDs, scores or usage."""
    path = root/'aggregate_progress.json'
    temporary = root/('aggregate_progress.pending-'+uuid.uuid4().hex)
    data = {'phase': phase, 'current_job': current_job, 'completed_rows': completed_rows,
            'job_rows': total_rows, 'status': status,
            'updated_at_utc': datetime.now(timezone.utc).isoformat()}
    try:
        temporary.write_bytes(canonical(data)+b'\n')
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_helpers():
    manifest = json.loads((HERE/'frozen_sources.json').read_text('utf-8'))
    for rel, entry in manifest.items():
        require(file_sha(HERE/rel) == entry['sha256'], 'FROZEN_SOURCE_CHANGED')
    flash = load_module('extension_flash_frozen', HERE/'frozen/deepseek_flash_capability_preflight_r1_20260921/flash_preflight.py')
    acceptance = load_module('extension_acceptance_frozen', HERE/'frozen/response_acceptance.py')
    return flash, acceptance


def render_payload(method, text, examples=None):
    require(type(text) is str, 'TEXT_MUST_BE_EXACT_STRING')
    require(method in PROMPT_VERSION, 'METHOD_SCOPE')
    role = 'cue' if method == 'M3' else 'zero_shot'
    prompt_name = 'fewshot_system_v1.txt' if method == 'FEW_SHOT' else role+'_system.txt'
    system = (HERE/'prompts'/prompt_name).read_text('utf-8')
    schema = json.loads((HERE/'prompts'/(role+'_schema.json')).read_text('utf-8'))
    user = {'review_text': text}
    if method == 'FEW_SHOT':
        require(type(examples) is list and len(examples) == 4, 'FOUR_FIXED_EXAMPLES_REQUIRED')
        require([e['fake_label'] for e in examples] == [0, 1, 0, 1], 'EXAMPLE_ORDER_CHANGED')
        require(all(set(e) == {'review_text', 'fake_label'} and type(e['review_text']) is str
                    and type(e['fake_label']) is int for e in examples), 'EXAMPLE_SCHEMA')
        require(text not in {e['review_text'] for e in examples}, 'TARGET_EXAMPLE_TEXT_OVERLAP')
        user = {'labeled_examples': examples, 'review_text': text}
    return {'model': MODEL, 'reasoning': {'effort': 'none'}, 'temperature': 0,
            'tools': [], 'tool_choice': 'none', 'instructions': system,
            'input': [{'role': 'user', 'content': json.dumps(user, ensure_ascii=False, separators=(',', ':'))}],
            'text': {'format': {'type': 'json_schema', 'name': role+'_response', 'schema': schema}},
            'max_output_tokens': 256 if role == 'cue' else 64}


def transport(payload, client_id):
    """Exact historical direct TLS origin/path/timeout; no retry or redirects."""
    key = os.environ.get('DEEPSEEK_API_KEY')
    require(bool(key), 'API_KEY_ENVIRONMENT_MISSING')
    connection = http.client.HTTPSConnection('api.deepseek.com', timeout=45,
                                             context=ssl.create_default_context())
    try:
        connection.request('POST', '/responses', body=canonical(payload), headers={
            'Authorization': 'Bearer '+key, 'Content-Type': 'application/json',
            'Accept': 'application/json', 'X-Client-Request-Id': client_id})
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def bound_rows(binding):
    path = Path(binding['path'])
    require(file_sha(path) == binding['sha256'], 'INPUT_IDENTITY_MISMATCH')
    fmt = binding.get('format', 'jsonl')
    id_key, text_key = binding.get('id_field', 'sample_id'), binding.get('text_field', 'text')
    if fmt == 'json_view':
        data = json.loads(path.read_text('utf-8'))
        ids, texts = data[id_key], data[text_key]
        require(len(ids) == len(texts), 'INPUT_LENGTH_MISMATCH')
        source = ({id_key: sid, text_key: text} for sid, text in zip(ids, texts))
    elif fmt == 'jsonl':
        source = (json.loads(line) for line in path.read_text('utf-8').splitlines() if line)
    elif fmt == 'csv':
        source = csv.DictReader(io.StringIO(path.read_text('utf-8-sig'), newline=''))
    else:
        raise GenerationStop('UNSUPPORTED_INPUT_FORMAT')
    rows = []
    for row in source:
        require(type(row[id_key]) is str and type(row[text_key]) is str, 'INPUT_STRING_TYPE')
        rows.append({'sample_id': row[id_key], 'text': row[text_key]})
    require(len(rows) > 0 and len({r['sample_id'] for r in rows}) == len(rows), 'EMPTY_OR_DUPLICATE_IDS')
    if 'rows' in binding:
        require(len(rows) == binding['rows'], 'INPUT_ROW_COUNT_MISMATCH')
    return rows


class ResultCache:
    def __init__(self, path, batch_id):
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (name TEXT PRIMARY KEY, value TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS results (cache_key TEXT PRIMARY KEY, state TEXT NOT NULL, result TEXT, response_id TEXT UNIQUE)')
        self.bind('batch_id', batch_id)
        stop = self.db.execute("SELECT value FROM metadata WHERE name='STOP'").fetchone()
        require(stop is None, 'PREVIOUS_GENERATION_STOP_'+(stop[0] if stop else ''))

    def bind(self, name, value):
        encoded = canonical(value).decode('utf-8')
        existing = self.db.execute('SELECT value FROM metadata WHERE name=?', (name,)).fetchone()
        require(existing is None or existing[0] == encoded, 'CACHE_BINDING_CHANGED')
        if existing is None:
            self.db.execute('INSERT INTO metadata VALUES (?,?)', (name, encoded))
            self.db.commit()

    def stop(self, code):
        self.db.execute("INSERT OR IGNORE INTO metadata VALUES ('STOP',?)", (code,))
        self.db.commit()
        raise GenerationStop(code)

    def result(self, key, payload, role, flash, acceptance, send=transport):
        existing = self.db.execute('SELECT state,result FROM results WHERE cache_key=?', (key,)).fetchone()
        if existing and existing[0] == 'FINAL':
            return json.loads(existing[1])
        if existing:
            # An interrupted POST is never retried or interpreted as a real score.
            result = {'status': 'TERMINAL_UNCERTAINTY', 'scores': None, 'returned_model': None,
                      'failure_code': 'INTERRUPTED_FIRST_PASS_NOT_RESENT', 'response_id': None}
        else:
            self.db.execute('INSERT INTO results(cache_key,state) VALUES (?,?)', (key, 'SENT'))
            self.db.commit()
            try:
                status, raw = send(payload, str(uuid.uuid4()))
            except TimeoutError:
                result = {'status': 'TERMINAL_UNCERTAINTY', 'scores': None, 'returned_model': None,
                          'failure_code': 'TRANSPORT_TIMEOUT_NOT_RESENT', 'response_id': None}
            except Exception:
                result = {'status': 'TERMINAL_UNCERTAINTY', 'scores': None, 'returned_model': None,
                          'failure_code': 'TRANSPORT_FAILURE_STOP_NO_RETRY', 'response_id': None}
                self._commit(key, result)
                self.stop('TRANSPORT_FAILURE_STOP_NO_RETRY')
            else:
                accepted = acceptance.classify_response(raw, status, payload, role, flash)
                # Usage is checked in memory by the original acceptance code and discarded.
                result = {'status': accepted['outcome'], 'scores': accepted['scores'],
                          'returned_model': accepted['returned_model'],
                          'failure_code': accepted['failure_code'], 'response_id': accepted['response_id']}
                self._commit(key, result)
                if accepted['queue_stop']:
                    self.stop(accepted['failure_code'])
                return result
        self._commit(key, result)
        return result

    def _commit(self, key, result):
        try:
            self.db.execute('UPDATE results SET state=?,result=?,response_id=? WHERE cache_key=?',
                            ('FINAL', canonical(result).decode('utf-8'), result['response_id'], key))
            self.db.commit()
        except sqlite3.IntegrityError:
            self.db.rollback()
            self.stop('DUPLICATE_PROVIDER_RESPONSE_ID')


def job_id(job):
    pieces = [job['method'], job['dataset']]
    if job['method'] == 'FEW_SHOT':
        pieces += [job['protocol'], 'mask_seed_'+str(job['example_mask_seed'])]
    return '/'.join(pieces+[job['split']])


def check_gate(job):
    if job['split'] != 'test':
        return {}
    gate = job.get('gate')
    require(type(gate) is dict and gate.get('sha256') and gate.get('path'), 'TEST_GATE_REQUIRED')
    require(file_sha(gate['path']) == gate['sha256'], 'TEST_SELECTION_OR_THRESHOLD_CHANGED')
    return {'selection_sha256' if job['method'] == 'M3' else 'validation_thresholds_sha256': gate['sha256']}


def output_job(root, job, rows, results, gate_fields):
    import numpy as np
    method = job['method']
    base = root/job_id(job)
    meta_rows = []
    valid = np.asarray([r['scores'] is not None for r in results], dtype=np.uint8)
    arrays = {'sample_ids': np.asarray([r['sample_id'] for r in rows], dtype=str)}
    if method == 'M3':
        arrays['cues'] = np.asarray([[res['scores'][k] for k in CUE_KEYS] if res['scores'] is not None
                                     else [0.5]*6 for res in results], dtype=np.float32)
        arrays['cue_valid'] = valid.astype(np.float32)
    else:
        arrays['probability'] = np.asarray([res['scores']['fake_review_probability'] if res['scores'] is not None
                                            else 0.5 for res in results], dtype=np.float64)
        arrays['valid'] = valid
    for row, res, is_valid in zip(rows, results, valid):
        meta_rows.append({'sample_id': row['sample_id'], 'text_sha256': sha(row['text'].encode('utf-8')),
                          'cue_valid': int(is_valid), 'provider_output_missing': not bool(is_valid),
                          'status': res['status'], 'returned_model': res['returned_model']})
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    npz_path = base.with_suffix('.npz')
    write_exact(npz_path, buf.getvalue())
    metadata_path = base.with_suffix('.metadata.json')
    write_json(metadata_path, meta_rows)
    schema_role = 'cue' if method == 'M3' else 'zero_shot'
    prompt_name = 'fewshot_system_v1.txt' if method == 'FEW_SHOT' else schema_role+'_system.txt'
    summary = {'method': method, 'dataset': job['dataset'], 'protocol': job['protocol'],
               'example_mask_seed': job.get('example_mask_seed'), 'training_seed': None,
               'split': job['split'], 'model': MODEL, 'requested_model': MODEL,
               'model_identity': IDENTITY, 'prompt_version': PROMPT_VERSION[method],
               'prompt_sha256': file_sha(HERE/'prompts'/prompt_name),
               'schema_sha256': file_sha(HERE/'prompts'/(schema_role+'_schema.json')),
               'input': job['input'], 'rows': len(rows),
               'prediction_npz': {'path': str(npz_path.resolve()), 'sha256': file_sha(npz_path)},
               'metadata': {'path': str(metadata_path.resolve()), 'sha256': file_sha(metadata_path)},
               **gate_fields}
    if method == 'FEW_SHOT':
        summary['example_selection_sha256'] = job['example_selection_sha256']
        summary['example_ids'] = job['example_ids']
    write_json(base.with_suffix('.json'), summary)
    return summary


def _generate(plan_path, phase, send=transport):
    plan = json.loads(Path(plan_path).read_text('utf-8'))
    require(plan.get('requested_model', MODEL) == MODEL, 'NO_MODEL_SUBSTITUTION')
    jobs = [job for job in plan['jobs'] if job['phase'] == phase]
    require(jobs, 'EMPTY_PHASE')
    root = Path(plan['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    flash, acceptance = frozen_helpers()
    cache = ResultCache(root/'final_response_cache.sqlite', plan['batch_id'])
    cache.bind('model_identity', IDENTITY)
    summaries = []
    for job in jobs:
        require(job['method'] in PROMPT_VERSION, 'METHOD_SCOPE')
        require(job['split'] in ('train', 'validation', 'valid', 'test'), 'SPLIT_SCOPE')
        require(job['method'] == 'M3' or job['split'] != 'train', 'DIRECT_TRAIN_TARGET_FORBIDDEN')
        gate_fields = check_gate(job)  # before any test source is opened
        cache.bind('job:'+job_id(job), job)
        rows = bound_rows(job['input'])
        results = []
        role = 'cue' if job['method'] == 'M3' else 'zero_shot'
        aggregate_progress(root, phase, job_id(job), 0, len(rows), 'RUNNING')
        for row in rows:
            payload = render_payload(job['method'], row['text'], job.get('examples'))
            key = sha(canonical([plan['batch_id'], job['method'], payload]))
            results.append(cache.result(key, payload, role, flash, acceptance, send))
            if len(results) % 25 == 0:
                aggregate_progress(root, phase, job_id(job), len(results), len(rows), 'RUNNING')
        summaries.append(output_job(root, job, rows, results, gate_fields))
        aggregate_progress(root, phase, job_id(job), len(results), len(rows), 'JOB_COMPLETE')
    manifest = {'phase': phase, 'requested_model': MODEL, 'model_identity': IDENTITY,
                'outputs': summaries}
    write_json(root/(phase+'_outputs.json'), manifest)
    if phase == 'M3_train_validation':
        datasets = {}
        for out in summaries:
            require(out['split'] in ('train', 'validation'), 'M3_DEVELOPMENT_SCOPE')
            datasets.setdefault(out['dataset'], {})[out['split']] = {
                'path': str(Path(out['prediction_npz']['path']).relative_to(root.resolve())).replace('\\', '/'),
                'sha256': out['prediction_npz']['sha256'],
                'metadata_path': str(Path(out['metadata']['path']).relative_to(root.resolve())).replace('\\', '/'),
                'metadata_sha256': out['metadata']['sha256']}
        require(all(set(value) == {'train', 'validation'} for value in datasets.values()), 'M3_SPLIT_INCOMPLETE')
        write_json(root/'M3_train_validation_manifest.json', {'method': 'M3', 'feature_keys': CUE_KEYS,
                   'request_model': MODEL, 'model_identity': IDENTITY, 'prompt_version': PROMPT_VERSION['M3'],
                   'prompt_sha256': file_sha(HERE/'prompts/cue_system.txt'), 'datasets': datasets})
    if phase == 'M3_test':
        require(all(out['method'] == 'M3' and out['split'] == 'test' for out in summaries), 'M3_TEST_SCOPE')
        selections = {out['selection_sha256'] for out in summaries}
        require(len(selections) == 1, 'M3_SELECTION_BINDING_MISMATCH')
        cue_manifest = {'selection_sha256': selections.pop(), 'requested_model': MODEL,
                        'prompt_version': PROMPT_VERSION['M3'],
                        'prompt_sha256': file_sha(HERE/'prompts/cue_system.txt'),
                        'datasets': {out['dataset']: out['prediction_npz'] for out in summaries}}
        write_json(plan['test_cues_manifest_path'], cue_manifest)
    cache.db.close()
    aggregate_progress(root, phase, None, sum(out['rows'] for out in summaries),
                       sum(out['rows'] for out in summaries), 'PHASE_COMPLETE')
    return {'phase': phase, 'completed_jobs': len(jobs), 'completed_rows': sum(out['rows'] for out in summaries)}


def generate(plan_path, phase, send=transport):
    # Serializes phases sharing the same first-pass cache. The process-level lock
    # is released by the OS after a crash, unlike scientific results and seals.
    plan = json.loads(Path(plan_path).read_text('utf-8'))
    root = Path(plan['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    with (root/'generation.lock').open('a+b') as lock:
        if os.name == 'posix':
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise GenerationStop('ANOTHER_API_PHASE_IS_RUNNING') from None
        return _generate(plan_path, phase, send)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--phase', required=True)
    args = parser.parse_args()
    require(bool(os.environ.get('DEEPSEEK_API_KEY')), 'API_KEY_ENVIRONMENT_MISSING')
    try:
        print(json.dumps(generate(args.plan, args.phase), ensure_ascii=False), flush=True)
    except GenerationStop as exc:
        print('GENERATION_STOP='+str(exc), flush=True)
        raise SystemExit(2) from None
    except Exception as exc:
        print('GENERATION_STOP=LOCAL_RUNTIME_'+type(exc).__name__, flush=True)
        raise SystemExit(3) from None


if __name__ == '__main__':
    main()
