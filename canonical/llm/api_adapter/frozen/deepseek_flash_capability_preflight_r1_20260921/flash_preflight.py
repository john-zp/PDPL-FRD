"""Five preregistered synthetic-only, first-pass DeepSeek Responses requests."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import uuid
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'deepseek_generator_capability_preflight_r1'
OLD_RUNNER_SHA = 'c954ac3177940fa8c55220184a6c5e1a35c347b3001e908cdbd417f2ed918e72'
source = OLD / 'deepseek_preflight.py'
if hashlib.sha256(source.read_bytes()).hexdigest() != OLD_RUNNER_SHA:
    raise RuntimeError('SEALED_PREDECESSOR_CHANGED')
spec = importlib.util.spec_from_file_location('deepseek_frozen_predecessor', source)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
base = old.base
require = base.require
MODEL = 'deepseek-flash'
MAX_TOTAL_POSTS = 5
CASE_ORDER = ('english_cue_flash_r1', 'bengali_cue_flash_r1', 'long_cue_flash_r1',
              'english_zero_shot_flash_r1', 'bengali_zero_shot_flash_r1')
TEXTS = {
    'english': 'This is an invented account for an interface check. I placed a fictional green notebook on a shelf for two days. The paper felt smooth, but the cover bent at one corner. No real purchase, person, or research sample is described.',
    'bengali': 'এটি সফটওয়্যারের ইন্টারফেস পরীক্ষার জন্য তৈরি একটি কাল্পনিক বিবরণ। আমি একটি কাল্পনিক সবুজ খাতা দুই দিন তাকের ওপর রেখেছিলাম। কাগজটি মসৃণ মনে হয়েছে, কিন্তু মলাটের এক কোণ বেঁকে গিয়েছিল। এখানে কোনো বাস্তব ক্রয়, ব্যক্তি বা গবেষণার নমুনা বর্ণনা করা হয়নি।',
    'long': 'BEGIN_SYNTHETIC_LONG_20260918. ' + (
        'This invented notebook account is only a software-interface fixture. '
        'On a fictional Monday I placed the green notebook beside an empty folder. '
        'The first few pages lay flat, while a later page curled slightly at its corner. '
        'On the following day I moved it to a wooden shelf and wrote a short list in pencil. '
        'The cover protected the pages from light pressure but bent at one corner. '
        'I did not measure paper weight, long-term durability, or manufacturing quality. '
        'No real buyer, seller, dataset, experimental label, or external information is included. '
        'The same imaginary observation is repeated solely to make a longer UTF-8 input. '
    ) * 12 + ' END_SYNTHETIC_LONG_20260918.',
}


def build_requests():
    roles = base.frozen_roles()
    cases = []
    for case_id in CASE_ORDER:
        category = case_id.split('_', 1)[0]
        role = 'zero_shot' if 'zero_shot' in case_id else 'cue'
        system, schema = roles[role]
        text = TEXTS[category]
        payload = {
            'model': MODEL, 'reasoning': {'effort': 'none'}, 'temperature': 0,
            'tools': [], 'tool_choice': 'none', 'instructions': system,
            'input': [{'role': 'user', 'content': json.dumps({'review_text': text},
                        ensure_ascii=False, separators=(',', ':'))}],
            'text': {'format': {'type': 'json_schema', 'name': role + '_response', 'schema': schema}},
            'max_output_tokens': 256 if role == 'cue' else 64,
        }
        cases.append({'id': case_id, 'role': role, 'category': category, 'payload': payload})
    require(len(cases) == 5 and len(cases) == MAX_TOTAL_POSTS, 'BUDGET_EXCEEDED')
    return cases


def plain(value):
    """Convert already parsed JSON numbers for inspectable metadata, never repair outputs."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def body_id(envelope):
    value = envelope.get('id')
    require(type(value) is str and 0 < len(value) <= 256 and value.strip() == value
            and all(33 <= ord(c) <= 126 for c in value), 'MISSING_OR_INVALID_BODY_RESPONSE_ID')
    return value


def validate(envelope, case):
    require(type(envelope) is dict, 'INVALID_RESPONSE_ENVELOPE')
    body_id(envelope)
    require(envelope.get('object') == 'response', 'INVALID_RESPONSE_OBJECT')
    require(envelope.get('model') == MODEL, 'RETURNED_MODEL_MISMATCH')
    require(envelope.get('status') == 'completed', 'RESPONSE_NOT_COMPLETED')
    require(envelope.get('error') is None and envelope.get('incomplete_details') is None,
            'ERROR_OR_INCOMPLETE_RESPONSE')
    usage = base.safe_usage(envelope)
    require(usage.get('status') == 'RETURNED' and
            all(k in usage for k in ('input_tokens', 'output_tokens', 'total_tokens', 'reasoning_tokens')),
            'REQUIRED_USAGE_MISSING')
    require(usage['input_tokens'] > 0 and usage['output_tokens'] > 0 and
            usage['total_tokens'] == usage['input_tokens'] + usage['output_tokens'], 'USAGE_INCONSISTENT')
    require(usage['reasoning_tokens'] == 0, 'REASONING_TOKENS_NONZERO')
    echoes = {}
    for field, expected in (('temperature', 0), ('top_p', 1)):
        if field in envelope:
            require(type(envelope[field]) is Decimal and envelope[field] == expected,
                    'ECHO_' + field.upper() + '_MISMATCH')
        echoes[field] = plain(envelope[field]) if field in envelope else 'NOT_RETURNED'
    if 'reasoning' in envelope:
        require(type(envelope['reasoning']) is dict and envelope['reasoning'].get('effort') == 'none',
                'ECHO_REASONING_MISMATCH')
    echoes['reasoning'] = plain(envelope.get('reasoning', 'NOT_RETURNED'))
    for field, expected in (('store', False), ('tools', []), ('tool_choice', 'none'),
                            ('previous_response_id', None), ('conversation', None)):
        if field in envelope:
            require(type(envelope[field]) is type(expected) and envelope[field] == expected,
                    'ECHO_' + field.upper() + '_MISMATCH')
        echoes[field] = plain(envelope[field]) if field in envelope else 'NOT_RETURNED'
    for field in ('history', 'messages'):
        require(field not in envelope or envelope[field] == [], 'UNEXPECTED_RESPONSE_HISTORY')
    if 'text' in envelope:
        fmt = envelope['text'].get('format') if type(envelope['text']) is dict else None
        require(type(fmt) is dict and fmt.get('type') == 'json_schema', 'ECHO_SCHEMA_MODE_MISMATCH')
        for key in ('name', 'schema'):
            if key in fmt:
                require(plain(fmt[key]) == case['payload']['text']['format'][key], 'ECHO_SCHEMA_MISMATCH')
        echoes['text'] = plain(envelope['text'])
    else:
        echoes['text'] = 'NOT_RETURNED'
    output = envelope.get('output')
    require(type(output) is list and len(output) == 1, 'UNEXPECTED_OUTPUT_BLOCKS')
    message = output[0]
    require(type(message) is dict and message.get('type') == 'message' and
            message.get('role') == 'assistant' and message.get('status') == 'completed',
            'NON_MESSAGE_OR_INCOMPLETE_OUTPUT')
    content = message.get('content')
    require(type(content) is list and len(content) == 1, 'UNEXPECTED_CONTENT_BLOCKS')
    part = content[0]
    require(type(part) is dict and part.get('type') == 'output_text', 'REFUSAL_OR_NON_TEXT_OUTPUT')
    require(part.get('annotations', []) == [], 'UNEXPECTED_ANNOTATIONS')
    require(type(part.get('text')) is str, 'MISSING_OUTPUT_TEXT')
    scores = base.parse_scores(part['text'], case['role'])
    return scores, echoes, usage


REFERENCE_R2_SHA = '69e6b7a54e077b37d3ee29bcfb9a66b919fc20e141c835d35d893cfcf4fd5c62'


def write_bytes_new(path, blob):
    """Exclusive append artifact, durable before issuing or accepting a request."""
    with path.open('xb') as stream:
        stream.write(blob)
        stream.flush()
        os.fsync(stream.fileno())
    if os.name != 'nt':
        descriptor = os.open(path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_json_new(path, value):
    write_bytes_new(path, base.json_bytes(value) + b'\n')


def verify_code_seal():
    seal = HERE / 'CODE_SHA256SUMS'
    records = []
    for line in seal.read_text(encoding='utf-8').splitlines():
        expected, relative = line.split('  ', 1)
        require(Path(relative).name == relative, 'INVALID_CODE_SEAL_PATH')
        require(base.digest((HERE / relative).read_bytes()) == expected, 'FLASH_CODE_SEAL_MISMATCH')
        records.append(relative)
    require(len(records) == len(set(records)) and {'flash_preflight.py',
        'test_flash_preflight.py', 'preflight_config_binding.json'} <= set(records),
        'FLASH_CODE_SEAL_SCOPE_MISMATCH')
    reference = HERE.parent / 'deepseek_generator_capability_preflight_r2' / 'deepseek_preflight_r2.py'
    require(base.digest(reference.read_bytes()) == REFERENCE_R2_SHA, 'SEALED_R2_REFERENCE_CHANGED')
    binding = json.loads((HERE / 'preflight_config_binding.json').read_bytes())
    require(binding['model'] == MODEL and binding['maximum_synthetic_posts'] == MAX_TOTAL_POSTS,
            'FLASH_CONFIG_BINDING_SCOPE_CHANGED')
    config = HERE.parent / binding['relative_effective_config_path']
    require(config.resolve().is_relative_to(HERE.parent.resolve()), 'CONFIG_PATH_OUTSIDE_EXPERIMENTS')
    require(base.digest(config.read_bytes()) == binding['effective_config_sha256'],
            'FLASH_EFFECTIVE_CONFIG_HASH_MISMATCH')
    return {'code_seal_sha256': base.digest(seal.read_bytes()),
        'effective_config_sha256': binding['effective_config_sha256'],
        'reference_r2_runner_sha256': REFERENCE_R2_SHA}


def base_receipt():
    return {'status': 'DEEPSEEK_FLASH_PREFLIGHT_FAIL_STOPPED',
        'request_model_id': MODEL, 'immutable_provider_snapshot_guarantee': 'NOT AVAILABLE',
        'reproducibility_object': 'SEALED FIRST-PASS RESPONSE CACHE',
        'maximum_synthetic_posts': MAX_TOTAL_POSTS, 'automatic_retries': 0,
        'dataset_generation_authorized_by_this_runner': False,
        'training_authorized': False, 'test_execution_authorized': False,
        'dataset_files_read': 0, 'checkpoint_files_read': 0, 'formal_cache_created': False,
        'seed_sent': False, 'synthetic_responses_eligible_for_research_cache': False,
        'generation_determinism_claimed': False}


def seal_execution(output):
    """A new final evidence seal; never replaces a response, receipt or previous seal."""
    files = sorted(path for path in output.iterdir() if path.is_file())
    content = ''.join(base.digest(path.read_bytes()) + '  ' + path.name + '\n' for path in files)
    write_bytes_new(output / 'SHA256SUMS', content.encode('utf-8'))


def run_suite(output, transport_fn=old.transport, credential_present=False, check_seal=True):
    receipt = base_receipt()
    if not credential_present:
        return dict(receipt, failure_code='CREDENTIAL_ABSENT_NO_HTTP', attempted_posts=0)
    bindings = verify_code_seal() if check_seal else {'offline_test_only': True}
    cases = build_requests()
    require(len(cases) == MAX_TOTAL_POSTS, 'SYNTHETIC_CASE_COUNT_CHANGED')
    output.mkdir(parents=True, exist_ok=True)
    require(not any(output.iterdir()), 'PRIOR_ATTEMPT_PRESENT_NO_RESEND')
    plan = []
    for ordinal, case in enumerate(cases, 1):
        payload_sha = base.digest(base.json_bytes(case['payload']))
        plan.append({'synthetic_ordinal': ordinal, 'case_id': case['id'],
            'request_payload_canonical_sha256': payload_sha,
            'cache_key': 'SYNTHETIC_ONLY:deepseek_flash_r1:' + payload_sha})
    write_json_new(output / 'run_started.json', {'started_at_utc': base.now(),
        'runner_sha256': base.digest(Path(__file__).read_bytes()), 'cases': plan,
        'planned_posts': len(cases), 'total_post_cap': MAX_TOTAL_POSTS, 'bindings': bindings,
        'authorization': 'USER_APPROVED_DEEPSEEK_FLASH_FIVE_SYNTHETIC_CASES',
        'automatic_retries': 0, 'no_formal_research_inputs': True})
    completed, seen_ids, attempted, failure_code = [], set(), 0, None
    for case, planned in zip(cases, plan):
        payload = base.json_bytes(case['payload'])
        review = json.loads(case['payload']['input'][0]['content'])['review_text']
        record = dict(planned, role=case['role'], category=case['category'],
            client_request_id=str(uuid.uuid4()), request_timestamp_utc=base.now(),
            request_bytes=len(payload), review_characters=len(review),
            review_utf8_bytes=len(review.encode('utf-8')), client_input_truncation=False,
            response_raw_body_sha256=None, parsed_output_sha256=None, response_id=None,
            http_status=None, returned_model=None, raw_response_saved=False,
            retry_count=0, schema_validated=False)
        write_json_new(output / (case['id'] + '_request.json'), case['payload'])
        write_json_new(output / (case['id'] + '_attempt.json'), record)
        attempted += 1
        try:
            status, headers, raw = transport_fn('POST', '/responses', payload, record['client_request_id'])
            # Preserve bytes BEFORE parsing/status/schema checks. An invalid completed
            # response is still first-pass evidence and may never be requested again.
            require(type(raw) is bytes, 'TRANSPORT_RAW_BODY_TYPE')
            write_bytes_new(output / (case['id'] + '_response_raw.bin'), raw)
            record.update(http_status=status, response_raw_body_sha256=base.digest(raw),
                response_bytes=len(raw), raw_response_saved=True,
                header_ids={k: old.safe_id(headers.get(k)) for k in old.HEADER_IDS})
            envelope = base.strict_json(raw)
            if type(envelope) is dict:
                old.response_metadata(record, status, headers, envelope)
                if type(envelope.get('id')) is str:
                    record['response_id'] = body_id(envelope)
                if type(envelope.get('usage')) is dict:
                    record['token_usage'] = base.safe_usage(envelope)
            require(status == 200, 'HTTP_ERROR_STOP_NO_RETRY')
            scores, echoes, usage = validate(envelope, case)
            require(record['response_id'] not in seen_ids, 'DUPLICATE_BODY_RESPONSE_ID')
            seen_ids.add(record['response_id'])
            if case['category'] == 'long':
                require(usage['input_tokens'] > 1500, 'LONG_INPUT_TOKEN_COUNT_UNEXPECTEDLY_SMALL')
            write_json_new(output / (case['id'] + '_parsed_output.json'), scores)
            record.update(outcome='PASS', parsed_output_sha256=base.digest(base.json_bytes(scores)),
                echoed_config=echoes, token_usage=usage, schema_validated=True,
                no_output_truncation_observed=True)
            completed.append(case['id'])
        except Exception as exc:
            failure_code = old.failure(exc)
            record.update(outcome='FAIL_STOPPED', failure_code=failure_code,
                automatic_retry=False,
                transport_outcome_unknown=record['http_status'] is None)
        record['response_timestamp_utc'] = base.now()
        write_json_new(output / (case['id'] + '_response_metadata.json'), record)
        if failure_code:
            break
    receipt.update(status='DEEPSEEK_FLASH_PREFLIGHT_FAIL_STOPPED' if failure_code else
        'DEEPSEEK_FLASH_PREFLIGHT_PASS', attempted_posts=attempted,
        schema_valid_responses=len(completed), completed_case_ids=completed,
        failure_code=failure_code, completed_at_utc=base.now(), bindings=bindings,
        response_id_unique_count=len(seen_ids), all_completed_raw_bodies_preserved=True,
        temperature_evidence='REQUEST_ACCEPTANCE_AND_RESPONSE_ECHO_IF_PRESENT',
        reasoning_evidence='REQUEST_ACCEPTANCE_ZERO_REASONING_TOKENS_AND_ECHO_IF_PRESENT',
        provider_internal_parameter_execution_certified=False)
    write_json_new(output / 'execution_receipt.json', receipt)
    seal_execution(output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute-synthetic', action='store_true')
    args = parser.parse_args()
    require(args.execute_synthetic, 'EXPLICIT_SYNTHETIC_EXECUTION_FLAG_REQUIRED')
    present = 'DEEPSEEK_API_KEY' in os.environ
    try:
        receipt = run_suite(HERE / 'execution', credential_present=present)
    except Exception as exc:
        receipt = dict(base_receipt(), failure_code=old.failure(exc), credential_present=present)
    # This compact record contains only engineering metadata, never input or outputs.
    print(json.dumps(receipt, ensure_ascii=False))
    return 0 if receipt['status'] == 'DEEPSEEK_FLASH_PREFLIGHT_PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
