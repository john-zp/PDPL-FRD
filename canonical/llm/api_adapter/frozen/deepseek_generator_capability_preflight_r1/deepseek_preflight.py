"""Two explicit, one-shot synthetic capability phases; never a provider certification."""
import argparse
import http.client
import importlib.util
import json
import os
import re
import ssl
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'llm_generator_capability_preflight_r2' / 'synthetic_preflight.py'
SOURCE_SHA = '33f167a5178ea26f347262e62f0a5075430a076bcb572404561ef0959c3c903a'
import hashlib
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
    raise RuntimeError('SEALED_HELPER_CHANGED')
spec = importlib.util.spec_from_file_location('frozen_synthetic_helper', SOURCE)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
require = base.require
ENDPOINT = 'https://api.deepseek.com'
HEADER_IDS = ('x-request-id', 'request-id', 'x-ds-request-id')
ERROR_VALUES = frozenset(('invalid_request_error', 'authentication_error', 'permission_error',
    'rate_limit_error', 'server_error', 'api_error', 'invalid_request', 'invalid_api_key',
    'insufficient_quota', 'model_not_found', 'unsupported_parameter', 'unsupported_value',
    'invalid_parameter', 'invalid_value', 'missing_required_parameter', 'context_length_exceeded',
    'model', 'seed', 'reasoning', 'reasoning.effort', 'temperature', 'top_p', 'store', 'tools',
    'tool_choice', 'text', 'text.format', 'text.format.strict', 'text.format.schema',
    'max_output_tokens', 'input', 'instructions'))


def safe_id(value, kind='id'):
    if type(value) is not str or len(value) > 160:
        return None
    pattern = (r'deepseek-[A-Za-z0-9_.-]+' if kind == 'model' else
        r'(?:(?:resp|req|request|chatcmpl)[_-][A-Za-z0-9_-]+|[0-9a-fA-F]{16,64}|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})')
    return value if re.fullmatch(pattern, value) else None


def build_requests(model):
    require(safe_id(model, 'model') is not None, 'UNSAFE_MODEL_ID')
    cases = base.build_requests()
    for case in cases:
        case['payload']['model'] = model
    return cases


def transport(method, path, payload, client_id):
    """Fixed origin/path, direct TLS, no retry/redirect/proxy or credential persistence."""
    require((method, path) in (('GET', '/models'), ('POST', '/responses')), 'TRANSPORT_SCOPE')
    connection = http.client.HTTPSConnection('api.deepseek.com', timeout=45,
                                             context=ssl.create_default_context())
    try:
        connection.request(method, path, body=payload, headers={
            'Authorization': 'Bearer ' + os.environ['DEEPSEEK_API_KEY'],
            'Content-Type': 'application/json', 'Accept': 'application/json',
            'X-Client-Request-Id': client_id})
        response = connection.getresponse()
        return response.status, {key: response.getheader(key) for key in HEADER_IDS}, response.read()
    finally:
        connection.close()


def receipt(phase, reason, present, **extra):
    return {'status': 'DEEPSEEK_GENERATOR_PREFLIGHT_STOPPED', 'phase': phase,
        'completion_reason': reason, 'credential_present': present, 'completed_at_utc': base.now(),
        'seed_acceptance_is_sufficient_evidence': False, 'seed_effect': 'UNVERIFIED', 'provider_capability_certified': False,
        'retry_count': 0, 'formal_generation_authorized': False, 'training_authorized': False,
        'test_execution_authorized': False, 'dataset_files_read': 0, 'checkpoint_files_read': 0,
        'formal_cue_cache_created': False, 'promoted_to_final_generator_manifest': False, **extra}


def begin(output, phase):
    output.mkdir(parents=True, exist_ok=True)
    base.frozen_roles()
    base.write_new(output / (phase + '_started.json'), {'phase': phase, 'started_at_utc': base.now(),
        'endpoint': ENDPOINT, 'helper_sha256': SOURCE_SHA, 'r1_seal_sha256': base.SEAL_SHA,
        'runner_sha256': base.digest(Path(__file__).read_bytes()), 'automatic_retry': False})


def response_metadata(record, status, headers, envelope):
    record['http_status'] = status
    record['header_ids'] = {key: safe_id(headers.get(key)) for key in HEADER_IDS}
    if type(envelope) is not dict:
        return
    record['response_id'] = safe_id(envelope.get('id'))
    record['returned_model'] = safe_id(envelope.get('model'), 'model')
    record['response_status'] = envelope.get('status') if envelope.get('status') in (
        'completed', 'failed', 'incomplete', 'queued', 'in_progress', 'cancelled') else None
    # Non-whitelisted provider strings are never written, including error.message.
    error = envelope.get('error')
    if type(error) is dict:
        record['http_error'] = {field: error.get(field) if type(error.get(field)) is str
            and error[field] in ERROR_VALUES else 'WITHHELD_OR_ABSENT' for field in ('type', 'code', 'param')}
    record['metadata_field_present'] = {field: field in envelope for field in ('model_version', 'system_fingerprint')}
    for field in ('model_version', 'system_fingerprint'):
        value = envelope.get(field)
        pattern = r'(?:(?:deepseek|DeepSeek)-[A-Za-z0-9_.-]+|[0-9]{4}-[0-9]{2}-[0-9]{2})' if field == 'model_version' else r'fp_[0-9a-fA-F]{8,64}'
        record[field] = value if type(value) is str and re.fullmatch(pattern, value) else None


def call(transport_fn, method, path, payload, record):
    status, headers, raw = transport_fn(method, path, payload, record['client_request_id'])
    record.update(http_status=status, header_ids={key: safe_id(headers.get(key)) for key in HEADER_IDS})
    try:
        envelope = base.strict_json(raw)
    except base.PreflightFailure:
        require(200 <= status < 300, 'HTTP_ERROR_STOP_NO_RETRY')
        raise
    response_metadata(record, status, headers, envelope)
    require(200 <= status < 300, 'HTTP_ERROR_STOP_NO_RETRY')
    require(type(envelope) is dict, 'INVALID_RESPONSE_ENVELOPE')
    return envelope


def failure(exc):
    return str(exc) if type(exc) is base.PreflightFailure else type(exc).__name__


def inventory(output, transport_fn=transport, credential_present=False):
    if not credential_present:
        return receipt('inventory', 'CREDENTIAL_ABSENT_NO_HTTP', False, attempted_http=0, inventory_success=False)
    begin(output, 'inventory')
    record = {'client_request_id': str(uuid.uuid4()), 'method': 'GET', 'path': '/models'}
    models, reason = [], 'INVENTORY_RECEIVED_MODEL_SELECTION_REQUIRED'
    try:
        env = call(transport_fn, 'GET', '/models', None, record)
        require(env.get('object') == 'list' and type(env.get('data')) is list and env['data'], 'INVALID_MODEL_LIST')
        for item in env['data']:
            require(type(item) is dict and safe_id(item.get('id'), 'model'), 'UNSAFE_INVENTORY_MODEL_ID')
            models.append({'id': item['id'], 'object': item.get('object') if item.get('object') == 'model' else None,
                           'owned_by': item.get('owned_by') if item.get('owned_by') == 'deepseek' else None})
        require(len({item['id'] for item in models}) == len(models), 'DUPLICATE_MODEL_IDS')
    except Exception as exc:
        reason = failure(exc)
    result = receipt('inventory', reason, True, attempted_http=1, inventory_success=
        reason == 'INVENTORY_RECEIVED_MODEL_SELECTION_REQUIRED', models=models, metadata=record)
    base.write_new(output / 'inventory_receipt.json', result)
    return result


def validate(envelope, case):
    require(safe_id(envelope.get('id')), 'MISSING_OR_UNSAFE_RESPONSE_ID')
    require(envelope.get('model') == case['payload']['model'], 'RETURNED_MODEL_MISMATCH')
    # Only an in-memory compatibility shim: the frozen helper then validates its
    # provider-independent envelope/echo/schema rules. No altered response is saved.
    local = dict(envelope, model=base.MODEL)
    return base.validate_response(local, case)


def probe(output, model, transport_fn=transport, credential_present=False):
    if not credential_present:
        return receipt('probe', 'CREDENTIAL_ABSENT_NO_HTTP', False, attempted_http=0)
    prior = json.loads((output / 'inventory_receipt.json').read_bytes())
    require(prior.get('inventory_success') is True and prior.get('attempted_http') == 1,
            'SUCCESSFUL_INVENTORY_REQUIRED')
    require(model in [item['id'] for item in prior['models']], 'MODEL_NOT_IN_ACTUAL_INVENTORY')
    cases = build_requests(model)
    begin(output, 'probe')
    completed, attempted, reason = [], 0, 'SIX_SYNTHETIC_RESPONSES_OBSERVED_NO_CAPABILITY_CERTIFICATION'
    for case in cases:
        body = base.json_bytes(case['payload'])
        record = {'case_id': case['id'], 'role': case['role'], 'client_request_id': str(uuid.uuid4()),
                  'request_sha256': base.digest(body), 'attempted_at_utc': base.now()}
        base.write_new(output / (case['id'] + '_request.json'), case['payload'])
        base.write_new(output / (case['id'] + '_attempt.json'), record)
        attempted += 1
        try:
            env = call(transport_fn, 'POST', '/responses', body, record)
            require(any(record['header_ids'].values()), 'MISSING_OR_UNSAFE_SERVER_REQUEST_ID')
            record['token_usage'] = base.safe_usage(env)
            scores, echoes = validate(env, case)
            record.update(outcome='SCHEMA_VALID_OBSERVATION', parsed_output=scores, echoed_config=echoes,
                          numeric_output_sha256=base.digest(base.json_bytes(scores)), seed_effect='UNVERIFIED')
            completed.append(case['id'])
        except Exception as exc:
            reason = failure(exc)
            record.update(outcome='FAIL_STOPPED', failure_code=reason)
        base.write_new(output / (case['id'] + '_response_metadata.json'), record)
        if record['outcome'] == 'FAIL_STOPPED':
            break
    result = receipt('probe', reason, True, selected_model=model, attempted_posts=attempted,
        total_http_including_inventory=1 + attempted, schema_valid_responses=len(completed),
        completed_case_ids=completed, model_selection='MANUAL_EXPLICIT_CLI', maximum_posts=6)
    base.write_new(output / 'probe_receipt.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_mutually_exclusive_group(required=True)
    phases.add_argument('--inventory', action='store_true')
    phases.add_argument('--probe-model')
    args = parser.parse_args()
    phase = 'inventory' if args.inventory else 'probe'
    present = 'DEEPSEEK_API_KEY' in os.environ
    try:
        result = inventory(HERE / 'execution', credential_present=present) if args.inventory else \
            probe(HERE / 'execution', args.probe_model, credential_present=present)
    except Exception as exc:
        result = receipt(phase, failure(exc), present, automatic_retry=False)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result['completion_reason'] in ('INVENTORY_RECEIVED_MODEL_SELECTION_REQUIRED',
        'SIX_SYNTHETIC_RESPONSES_OBSERVED_NO_CAPABILITY_CERTIFICATION') else 1


if __name__ == '__main__':
    raise SystemExit(main())
