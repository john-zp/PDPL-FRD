"""Pure first-pass response classification; no I/O, credentials, or repair.

Metadata assertions below follow the frozen deepseek_preflight_r2.py::validate
(SHA256 69e6b7a54e077b37d3ee29bcfb9a66b919fc20e141c835d35d893cfcf4fd5c62).
Only the formal terminal-output policy differs from synthetic fail-stop:
schema failure, refusal and output truncation retain the first response and
scores=None. The consumer applies the preregistered invalid-cue policy.
"""
from decimal import Decimal
import re


SCHEMA_FAILURE_CODES = frozenset({
    'INVALID_JSON', 'DUPLICATE_JSON_KEY', 'NONFINITE_JSON_LITERAL',
    'ROLE_SCHEMA_KEYS_MISMATCH', 'NONNUMERIC_OR_BOOL_VALUE', 'OUT_OF_RANGE_VALUE',
})
SAFE_CODES = SCHEMA_FAILURE_CODES | frozenset({
    'INVALID_RESPONSE_ENVELOPE', 'MISSING_OR_INVALID_BODY_RESPONSE_ID',
    'INVALID_RESPONSE_OBJECT', 'RETURNED_MODEL_MISMATCH', 'RESPONSE_NOT_COMPLETED',
    'ERROR_OR_INCOMPLETE_RESPONSE', 'REQUIRED_USAGE_MISSING', 'USAGE_INCONSISTENT',
    'REASONING_TOKENS_NONZERO', 'INVALID_USAGE_OBJECT', 'INVALID_USAGE_DETAILS',
    'TOKEN_COUNT_MUST_BE_NONNEGATIVE_INTEGER', 'ECHO_TEMPERATURE_MISMATCH',
    'ECHO_TOP_P_MISMATCH', 'ECHO_REASONING_MISMATCH', 'ECHO_STORE_MISMATCH',
    'ECHO_TOOLS_MISMATCH', 'ECHO_TOOL_CHOICE_MISMATCH',
    'ECHO_PREVIOUS_RESPONSE_ID_MISMATCH', 'ECHO_CONVERSATION_MISMATCH',
    'UNEXPECTED_RESPONSE_HISTORY', 'ECHO_SCHEMA_MODE_MISMATCH',
    'ECHO_SCHEMA_MISMATCH', 'UNEXPECTED_OUTPUT_BLOCKS',
    'NON_MESSAGE_OR_INCOMPLETE_OUTPUT', 'UNEXPECTED_CONTENT_BLOCKS',
    'REFUSAL_OR_NON_TEXT_OUTPUT', 'UNEXPECTED_ANNOTATIONS', 'MISSING_OUTPUT_TEXT',
    'UNKNOWN_ROLE',
})
SAFE_STATUSES = frozenset({'completed', 'incomplete', 'failed', 'queued',
                           'in_progress', 'cancelled'})


def _base_result(http_status):
    return {'http_status': http_status, 'response_id': None, 'returned_model': None,
            'response_status': None, 'scores': None, 'usage': None,
            'outcome': 'TERMINAL_FAILURE_QUEUE_STOPPED', 'operational_status': 'TERMINAL_FAILURE',
            'queue_stop': True, 'failure_code': None}


def _stop(result, code):
    return dict(result, outcome='TERMINAL_FAILURE_QUEUE_STOPPED', operational_status='TERMINAL_FAILURE',
                queue_stop=True, failure_code=code, scores=None)


def _terminal(result, outcome, code):
    status = 'TERMINAL_FAILURE' if outcome.startswith('TERMINAL_FAILURE_') else 'COMPLETED'
    return dict(result, outcome=outcome, operational_status=status,
                queue_stop=False, failure_code=code, scores=None)


def _safe_exception_code(exc, preflight):
    if type(exc) is preflight.base.PreflightFailure and str(exc) in SAFE_CODES:
        return str(exc)
    return 'RESPONSE_VALIDATION_INTERNAL_ERROR'


def check_identity_config(envelope, payload, preflight):
    """Check the actual unchanged envelope, using frozen metadata assertions.

No status/output substitution is performed. Status/error/output acceptance is
handled separately because formal refusal/truncation are terminal outcomes.
"""
    require = preflight.require
    require(type(envelope) is dict, 'INVALID_RESPONSE_ENVELOPE')
    preflight.body_id(envelope)
    require(envelope.get('object') == 'response', 'INVALID_RESPONSE_OBJECT')
    require(envelope.get('model') == preflight.MODEL, 'RETURNED_MODEL_MISMATCH')
    usage = preflight.base.safe_usage(envelope)
    require(usage.get('status') == 'RETURNED' and
            all(k in usage for k in ('input_tokens', 'output_tokens', 'total_tokens', 'reasoning_tokens')),
            'REQUIRED_USAGE_MISSING')
    require(usage['input_tokens'] > 0 and usage['output_tokens'] > 0 and
            usage['total_tokens'] == usage['input_tokens'] + usage['output_tokens'],
            'USAGE_INCONSISTENT')
    require(usage['reasoning_tokens'] == 0, 'REASONING_TOKENS_NONZERO')
    for field, expected in (('temperature', 0), ('top_p', 1)):
        if field in envelope:
            require(type(envelope[field]) is Decimal and envelope[field] == expected,
                    'ECHO_' + field.upper() + '_MISMATCH')
    if 'reasoning' in envelope:
        require(type(envelope['reasoning']) is dict and envelope['reasoning'].get('effort') == 'none',
                'ECHO_REASONING_MISMATCH')
    for field, expected in (('store', False), ('tools', []), ('tool_choice', 'none'),
                            ('previous_response_id', None), ('conversation', None)):
        if field in envelope:
            require(type(envelope[field]) is type(expected) and envelope[field] == expected,
                    'ECHO_' + field.upper() + '_MISMATCH')
    for field in ('history', 'messages'):
        require(field not in envelope or envelope[field] == [], 'UNEXPECTED_RESPONSE_HISTORY')
    if 'text' in envelope:
        fmt = envelope['text'].get('format') if type(envelope['text']) is dict else None
        require(type(fmt) is dict and fmt.get('type') == 'json_schema', 'ECHO_SCHEMA_MODE_MISMATCH')
        for key in ('name', 'schema'):
            if key in fmt:
                require(preflight.plain(fmt[key]) == payload['text']['format'][key], 'ECHO_SCHEMA_MISMATCH')
    return usage


def _output_kind(envelope):
    """Recognize explicit refusal without returning or interpreting its prose."""
    output = envelope.get('output')
    if type(output) is not list:
        return 'malformed'
    refusal = False
    for message in output:
        if type(message) is not dict or message.get('type') != 'message':
            return 'forbidden'
        if message.get('role') != 'assistant':
            return 'forbidden'
        content = message.get('content')
        if type(content) is not list:
            return 'malformed'
        for part in content:
            if type(part) is not dict:
                return 'malformed'
            kind = part.get('type')
            if kind == 'refusal':
                refusal = True
            elif kind != 'output_text':
                return 'forbidden'
    return 'refusal' if refusal else 'text'


def classify_response(raw, http_status, payload, role, preflight_module):
    """Return safe metadata only. Never retry, mutate input, or expose raw prose.

Duplicate response IDs/cache attempts are global ledger checks for the caller.
The caller hash-verifies payload and the imported preflight module beforehand.
"""
    result = _base_result(http_status if type(http_status) is int else None)
    preflight = preflight_module
    if type(raw) is not bytes or type(http_status) is not int:
        return _stop(result, 'INVALID_CLASSIFIER_INPUT')
    if role not in ('cue', 'zero_shot') or type(payload) is not dict:
        return _stop(result, 'INVALID_CLASSIFIER_INPUT')
    if payload.get('model') != preflight.MODEL:
        return _stop(result, 'REQUEST_MODEL_BINDING_MISMATCH')
    try:
        envelope = preflight.base.strict_json(raw)
    except Exception:
        return _stop(result, 'HTTP_ERROR_STOP_NO_RETRY' if not 200 <= http_status < 300
                     else 'OUTER_JSON_INVALID')
    if type(envelope) is dict:
        model = envelope.get('model')
        if type(model) is str and re.fullmatch(r'deepseek-[A-Za-z0-9_.-]{1,140}', model):
            result['returned_model'] = model
        status = envelope.get('status')
        result['response_status'] = status if type(status) is str and status in SAFE_STATUSES else None
        try:
            result['response_id'] = preflight.body_id(envelope)
        except Exception:
            pass
    if not 200 <= http_status < 300:
        return _stop(result, 'HTTP_ERROR_STOP_NO_RETRY')
    try:
        result['usage'] = check_identity_config(envelope, payload, preflight)
    except Exception as exc:
        return _stop(result, _safe_exception_code(exc, preflight))
    if envelope.get('error') is not None:
        return _stop(result, 'PROVIDER_ERROR_STOP_NO_RETRY')
    status = envelope.get('status')
    if status not in ('completed', 'incomplete'):
        return _stop(result, 'NONTERMINAL_OR_UNKNOWN_RESPONSE_STATUS')
    kind = _output_kind(envelope)
    if kind == 'forbidden':
        return _stop(result, 'UNEXPECTED_TOOL_REASONING_OR_OUTPUT_TYPE')
    if status == 'incomplete':
        details = envelope.get('incomplete_details')
        if type(details) is not dict:
            return _stop(result, 'INVALID_INCOMPLETE_DETAILS')
        if kind == 'malformed':
            return _stop(result, 'INVALID_INCOMPLETE_OUTPUT_STRUCTURE')
        if details.get('reason') == 'max_output_tokens':
            return _terminal(result, 'TERMINAL_FAILURE_TRUNCATION', 'OUTPUT_TOKEN_LIMIT')
        if details.get('reason') == 'content_filter':
            return _terminal(result, 'TERMINAL_FAILURE_REFUSAL', 'CONTENT_FILTER_REFUSAL')
        return _stop(result, 'UNKNOWN_INCOMPLETE_REASON')
    if envelope.get('incomplete_details') is not None:
        return _stop(result, 'ERROR_OR_INCOMPLETE_RESPONSE')
    if kind == 'refusal':
        output = envelope['output']
        if (len(output) != 1 or output[0].get('status') != 'completed' or
                len(output[0]['content']) != 1):
            return _stop(result, 'INVALID_REFUSAL_OUTPUT_STRUCTURE')
        return _terminal(result, 'COMPLETED_SCHEMA_FAILURE', 'REFUSAL')
    try:
        scores, _echoes, usage = preflight.validate(envelope, {'role': role, 'payload': payload})
    except Exception as exc:
        code = _safe_exception_code(exc, preflight)
        if code in SCHEMA_FAILURE_CODES:
            return _terminal(result, 'COMPLETED_SCHEMA_FAILURE', code)
        return _stop(result, code)
    return dict(result, scores=scores, usage=usage, outcome='COMPLETED_VALID',
                operational_status='COMPLETED', queue_stop=False, failure_code=None)
