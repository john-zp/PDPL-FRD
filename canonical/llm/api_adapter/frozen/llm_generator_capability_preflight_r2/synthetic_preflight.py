"""Six fixed synthetic requests only. Importing this module never reads credentials."""
import argparse
import hashlib
import http.client
import json
import os
import ssl
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROPOSAL = HERE.parent / 'llm_extension_protocol_proposal_r1'
MODEL = 'gpt-5.1-2025-11-13'
SEAL_SHA = 'ac6e774460272c3a2d1ec80d0551d129618e645b84f3c2174a1ae72c01fa140b'
SYSTEM_HASHES = {
    'cue': 'f669fee95231b69b6ba8adfd2abd151cd1b36b2d720b507b17787f16e594b9a0',
    'zero_shot': '0064fb9ef941c2747e46e3fb21c093492fee14250ddc36850e1b3f43c06f603d',
}
SCHEMA_HASHES = {
    'cue': 'd82c19bc434d1a4ff3e08882fb3eedfe11b59e24fa3605df91fbce9cd3766ff9',
    'zero_shot': '14f76a2974e6c32df6822734532b5344b0e617da8b6217f404a5af6e0cb7efe6',
}
CUE_KEYS = ('deception_likelihood', 'genericness', 'experiential_specificity',
            'promotional_tone', 'template_repetition', 'internal_inconsistency')
SYNTHETIC_TEXTS = (
    ('english', 'I used this fictional blue desk lamp for three evenings. Its switch was easy to reach, but the base wobbled on my desk. This is a handwritten synthetic review for a software capability check.'),
    ('bengali', 'এই কাল্পনিক নীল টেবিল ল্যাম্পটি আমি তিন সন্ধ্যা ব্যবহার করেছি। সুইচটি সহজে চাপা যায়, কিন্তু আমার টেবিলে ভিত্তিটি একটু দুলছিল। এটি সফটওয়্যারের সক্ষমতা যাচাইয়ের জন্য হাতে লেখা কৃত্রিম পর্যালোচনা।'),
    ('long', ('This is a handwritten synthetic review about an imaginary reading lamp, not a real product or dataset entry. '
     'On the first evening I assembled its base and placed it beside a notebook. The switch clicked clearly, and the light reached the middle of the page. '
     'The next evening I moved the lamp to the left side of the desk. A small shadow appeared near the binding, so I changed the angle. '
     'On the third evening I noticed that the base moved when I pressed the switch firmly. A folded card underneath reduced the movement, although that was inconvenient. '
     'The cable was long enough to reach the nearby outlet. I did not measure brightness, energy use, or durability, and I cannot make claims about those properties. '
     'The surface felt smooth and the color looked blue under the room light. I had no information about other buyers, sellers, ratings, or product history. '
     'For a short reading session the lamp was usable, but I would prefer a steadier base and a less prominent switch. '
     'This account is deliberately fictional. It supplies ordinary descriptive text solely for testing a fixed JSON response interface. '
     'No classification label, benchmark identity, training status, or suggested numerical answer is provided. '
     'The details repeat the same fictional use episode without introducing additional external context or requesting any action from the reader. ') * 4),
)


class PreflightFailure(Exception):
    """A fixed diagnostic code, never generated model prose."""


def require(condition, code):
    if not condition:
        raise PreflightFailure(code)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                      allow_nan=False).encode('utf-8')


def write_new(path, value):
    with path.open('xb') as stream:
        stream.write(json_bytes(value) + b'\n')


def now():
    return datetime.now(timezone.utc).isoformat()


def reject_constant(_value):
    raise PreflightFailure('NONFINITE_JSON_LITERAL')


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, 'DUPLICATE_JSON_KEY')
        obj[key] = value
    return obj


def strict_json(raw):
    try:
        return json.loads(raw, object_pairs_hook=unique_object, parse_float=Decimal,
                          parse_int=Decimal, parse_constant=reject_constant)
    except PreflightFailure:
        raise
    except (ValueError, TypeError, UnicodeError):
        raise PreflightFailure('INVALID_JSON') from None


def parse_scores(text, role):
    require(role in SYSTEM_HASHES, 'UNKNOWN_ROLE')
    obj = strict_json(text)
    keys = CUE_KEYS if role == 'cue' else ('fake_review_probability',)
    require(type(obj) is dict and set(obj) == set(keys), 'ROLE_SCHEMA_KEYS_MISMATCH')
    for value in obj.values():
        require(type(value) is Decimal, 'NONNUMERIC_OR_BOOL_VALUE')
        require(value.is_finite() and Decimal(0) <= value <= Decimal(1), 'OUT_OF_RANGE_VALUE')
    return {key: float(obj[key]) for key in keys}


def frozen_roles():
    seal = (PROPOSAL / 'SHA256SUMS').read_bytes()
    require(digest(seal) == SEAL_SHA, 'R1_SEAL_CHANGED')
    entries = [line.split('  ', 1) for line in seal.decode('utf-8').splitlines() if line]
    require(len(entries) == 7 and len({name for _, name in entries}) == 7, 'R1_SEAL_SCOPE_CHANGED')
    blobs = {}
    for expected, name in entries:
        require(Path(name).name == name, 'INVALID_SEAL_PATH')
        blob = (PROPOSAL / name).read_bytes()
        require(digest(blob) == expected, 'R1_ARTIFACT_CHANGED')
        blobs[name] = blob
    prompt = blobs['llm_prompt_draft.txt'].decode('utf-8')
    schema = json.loads(blobs['llm_output_schema.json'])
    roles = {}
    for role in SYSTEM_HASHES:
        start = f'=== ROLE {role} / SYSTEM BEGIN ===\n'
        end = f'\n=== ROLE {role} / SYSTEM END ==='
        require(prompt.count(start) == prompt.count(end) == 1, 'PROMPT_DELIMITER_MISMATCH')
        system = prompt.split(start, 1)[1].split(end, 1)[0]
        definition = schema['$defs'][role + '_response']
        require(digest(system.encode('utf-8')) == SYSTEM_HASHES[role], 'ROLE_SYSTEM_HASH_MISMATCH')
        require(digest(json_bytes(definition)) == SCHEMA_HASHES[role], 'ROLE_SCHEMA_HASH_MISMATCH')
        roles[role] = (system, definition)
    return roles


def build_requests():
    """Return the six hardcoded synthetic cases; no custom inputs or file loader."""
    roles = frozen_roles()
    cases = []
    for category, text in SYNTHETIC_TEXTS:
        for role, (system, schema) in roles.items():
            payload = {
                'model': MODEL, 'reasoning': {'effort': 'none'}, 'temperature': 0,
                'seed': 1729, 'store': False, 'tools': [], 'tool_choice': 'none',
                'instructions': system,
                'input': [{'role': 'user', 'content': json.dumps({'review_text': text},
                           ensure_ascii=False, separators=(',', ':'))}],
                'text': {'format': {'type': 'json_schema', 'name': role + '_response',
                         'strict': True, 'schema': schema}},
                'max_output_tokens': 256 if role == 'cue' else 64,
            }
            cases.append({'id': category + '_' + role, 'role': role, 'payload': payload})
    require(len(cases) == 6, 'SYNTHETIC_SCOPE_CHANGED')
    return cases


def safe_usage(envelope):
    usage = envelope.get('usage')
    if usage is None:
        return {'status': 'NOT_RETURNED'}
    require(type(usage) is dict, 'INVALID_USAGE_OBJECT')
    found = {'status': 'RETURNED'}
    fields = [(name, usage.get(name)) for name in ('input_tokens', 'output_tokens', 'total_tokens')]
    for container, field in [('output_tokens_details', 'reasoning_tokens'),
                              ('input_tokens_details', 'cached_tokens')]:
        details = usage.get(container)
        if details is not None:
            require(type(details) is dict, 'INVALID_USAGE_DETAILS')
            fields.append((field, details.get(field)))
    for name, value in fields:
        if value is not None:
            require(type(value) is Decimal and value.is_finite() and
                    value == value.to_integral_value() and 0 <= value <= 2**63-1,
                    'TOKEN_COUNT_MUST_BE_NONNEGATIVE_INTEGER')
            found[name] = int(value)
    return found


def validate_response(envelope, case):
    require(type(envelope) is dict, 'INVALID_RESPONSE_ENVELOPE')
    require(type(envelope.get('id')) is str and bool(envelope['id'].strip()), 'MISSING_RESPONSE_ID')
    require(envelope.get('model') == MODEL, 'RETURNED_MODEL_MISMATCH')
    require(envelope.get('status') == 'completed', 'RESPONSE_NOT_COMPLETED')
    require(envelope.get('error') is None and envelope.get('incomplete_details') is None,
            'ERROR_OR_INCOMPLETE_RESPONSE')
    require(safe_usage(envelope).get('reasoning_tokens', 0) == 0, 'REASONING_TOKENS_NONZERO')
    echoed = {}
    for field, expected in [('temperature', 0), ('top_p', 1), ('seed', 1729)]:
        if field in envelope:
            require(type(envelope[field]) is Decimal and envelope[field] == expected,
                    'ECHO_' + field.upper() + '_MISMATCH')
        echoed[field] = 'MATCH' if field in envelope else 'NOT_RETURNED'
    if 'reasoning' in envelope:
        require(type(envelope['reasoning']) is dict and envelope['reasoning'].get('effort') == 'none',
                'ECHO_REASONING_MISMATCH')
    echoed['reasoning_effort'] = 'MATCH' if 'reasoning' in envelope else 'NOT_RETURNED'
    for field, expected in [('store', False), ('tools', []), ('tool_choice', 'none'),
                            ('previous_response_id', None), ('conversation', None)]:
        if field in envelope:
            require(type(envelope[field]) is type(expected) and envelope[field] == expected,
                    'ECHO_' + field.upper() + '_MISMATCH')
        echoed[field] = 'MATCH' if field in envelope else 'NOT_RETURNED'
    for field in ('history', 'messages'):
        require(field not in envelope or envelope[field] == [], 'UNEXPECTED_RESPONSE_HISTORY')
    output = envelope.get('output')
    require(type(output) is list and len(output) == 1, 'UNEXPECTED_OUTPUT_BLOCKS')
    message = output[0]
    require(type(message) is dict and message.get('type') == 'message'
            and message.get('role') == 'assistant' and message.get('status') == 'completed',
            'NON_MESSAGE_OR_INCOMPLETE_OUTPUT')
    content = message.get('content')
    require(type(content) is list and len(content) == 1, 'UNEXPECTED_CONTENT_BLOCKS')
    part = content[0]
    require(type(part) is dict and part.get('type') == 'output_text', 'REFUSAL_OR_NON_TEXT_OUTPUT')
    require(part.get('annotations', []) == [], 'UNEXPECTED_ANNOTATIONS')
    require(type(part.get('text')) is str, 'MISSING_OUTPUT_TEXT')
    return parse_scores(part['text'], case['role']), echoed


def post_once(payload, client_id, key):
    """Direct fixed-origin HTTPS. No proxy, redirect handling or retries."""
    connection = http.client.HTTPSConnection('api.openai.com', timeout=45,
                                             context=ssl.create_default_context())
    try:
        connection.request('POST', '/v1/responses', body=payload, headers={
            'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
            'Accept': 'application/json', 'X-Client-Request-Id': client_id})
        response = connection.getresponse()
        return response.status, {'x-request-id': response.getheader('x-request-id')}, response.read()
    finally:
        connection.close()


def run_suite(output, transport, key):
    cases = build_requests()
    output.mkdir(parents=True, exist_ok=True)
    plan = [{'id': c['id'], 'role': c['role'], 'payload_sha256': digest(json_bytes(c['payload']))} for c in cases]
    write_new(output / 'run_started.json', {'started_at_utc': now(), 'r1_seal_sha256': SEAL_SHA,
              'runner_sha256': digest(Path(__file__).read_bytes()), 'requests': plan,
              'scope': 'SIX_HANDWRITTEN_SYNTHETIC_ONLY', 'max_posts': 6, 'retry_count': 0})
    completed = []
    attempted = 0
    failure = None
    for case in cases:
        client_id = str(uuid.uuid4())
        request_body = json_bytes(case['payload'])
        record = {'case_id': case['id'], 'role': case['role'], 'client_request_id': client_id,
                  'request_sha256': digest(request_body), 'attempted_at_utc': now()}
        write_new(output / (case['id'] + '_request.json'), case['payload'])
        write_new(output / (case['id'] + '_attempt.json'), record)
        attempted += 1
        try:
            status, headers, raw = transport(request_body, client_id, key)
            record.update(http_status=status, server_request_id=headers.get('x-request-id'),
                          response_sha256=digest(raw), response_bytes=len(raw))
            envelope = strict_json(raw)
            if type(envelope) is dict:
                for source, dest in [('id', 'response_id'), ('model', 'returned_model'),
                                      ('status', 'response_status')]:
                    record[dest] = envelope.get(source) if type(envelope.get(source)) is str else None
                record['token_usage'] = safe_usage(envelope)
            if status < 200 or status >= 300:
                error = envelope.get('error') if type(envelope) is dict else None
                record['http_error'] = {field: str(error[field]).replace(key, '[REDACTED]')
                    for field in ('type', 'code', 'param', 'message')
                    if type(error) is dict and error.get(field) is not None}
                raise PreflightFailure('HTTP_ERROR_STOP_NO_RETRY')
            require(type(record['server_request_id']) is str and bool(record['server_request_id'].strip()),
                    'MISSING_SERVER_REQUEST_ID')
            scores, echoes = validate_response(envelope, case)
            record.update(status='PASS', parsed_output=scores, echoed_config=echoes)
            # Only schema-valid synthetic responses can be retained as raw bytes.
            with (output / (case['id'] + '_valid_response.json')).open('xb') as stream:
                stream.write(raw)
            completed.append(case['id'])
        except Exception as exc:
            failure = str(exc) if type(exc) is PreflightFailure else type(exc).__name__
            record.update(status='FAIL_STOPPED', failure_code=failure,
                          invalid_generated_body_saved=False, automatic_retry=False)
        record['completed_at_utc'] = now()
        write_new(output / (case['id'] + '_response_metadata.json'), record)
        if failure:
            break
    receipt = {'status': 'SYNTHETIC_PREFLIGHT_FAIL_STOPPED' if failure else 'SYNTHETIC_PREFLIGHT_PASS_STOPPED',
               'completed_at_utc': now(), 'attempted_posts': attempted, 'passed_responses': len(completed),
               'completed_case_ids': completed, 'failure_code': failure, 'retry_count': 0,
               'formal_generation_authorized': False, 'training_authorized': False,
               'test_execution_authorized': False, 'dataset_files_read': 0, 'checkpoint_files_read': 0,
               'formal_cue_cache_created': False, 'promoted_to_final_generator_manifest': False}
    write_new(output / 'execution_receipt.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-synthetic', action='store_true')
    args = parser.parse_args()
    require(args.execute_synthetic, 'EXPLICIT_SYNTHETIC_EXECUTION_FLAG_REQUIRED')
    key = os.environ['OPENAI_API_KEY']
    require(bool(key), 'EMPTY_API_KEY')
    receipt = run_suite(HERE / 'execution', post_once, key)
    print(json.dumps(receipt, ensure_ascii=False))
    return 1 if receipt['failure_code'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
