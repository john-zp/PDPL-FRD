"""Offline Flash request specification and failure semantics; no network client.

Rendering is a pure operation. This module never sends an API request. The exact
system/schema bytes and effective configuration are checked before rendering.
"""
from pathlib import Path
import hashlib
import json

from .cue_cache import CUE_ORDER, ROLE_HASHES, _cue_array, canonical

MODEL = 'deepseek-flash'
EFFECTIVE_CONFIG_SHA256 = '91daeb8822162cbe1033a8616bf7f767e2c0f2abf8ad1c729d8469f0851bd12b'


def load_role_bindings(release_root=None):
    root = Path(release_root) if release_root is not None else Path(__file__).resolve().parents[2]
    roles = {}
    for role, name in [('cue', 'm3_cue'), ('zero_shot', 'm4_zero_shot')]:
        system = (root / 'prompts' / (name + '_system.txt')).read_bytes()
        schema_blob = (root / 'prompts' / ('m3_schema.json' if role == 'cue' else 'm4_schema.json')).read_bytes()
        schema = json.loads(schema_blob)
        if (hashlib.sha256(system).hexdigest(), hashlib.sha256(canonical(schema)).hexdigest()) != ROLE_HASHES[role]:
            raise ValueError('PROMPT_OR_SCHEMA_IDENTITY_CHANGED')
        roles[role] = {'system': system.decode('utf8'), 'schema': schema}
    config = root / 'configs/auxiliary/flash_effective_request_config.json'
    if hashlib.sha256(config.read_bytes()).hexdigest() != EFFECTIVE_CONFIG_SHA256:
        raise ValueError('EFFECTIVE_CONFIGURATION_CHANGED')
    return roles


def render_payload(text, role, roles):
    """Exact frozen Responses wire payload, including omitted unsupported fields."""
    if type(text) is not str or role not in ROLE_HASHES:
        raise ValueError('INVALID_RENDERER_INPUT')
    binding = roles[role]
    if (hashlib.sha256(binding['system'].encode('utf8')).hexdigest(),
        hashlib.sha256(canonical(binding['schema'])).hexdigest()) != ROLE_HASHES[role]:
        raise ValueError('RENDERER_BINDING_CHANGED')
    return {'model': MODEL, 'reasoning': {'effort': 'none'}, 'temperature': 0,
        'tools': [], 'tool_choice': 'none', 'instructions': binding['system'],
        'input': [{'role': 'user', 'content': json.dumps({'review_text': text}, ensure_ascii=False, separators=(',', ':'))}],
        'text': {'format': {'type': 'json_schema', 'name': role + '_response', 'schema': json.loads(canonical(binding['schema']))}},
        'max_output_tokens': 256 if role == 'cue' else 64}


def request_key(text_sha, role):
    if role not in ROLE_HASHES or len(text_sha) != 64 or any(c not in '0123456789abcdef' for c in text_sha):
        raise ValueError('INVALID_EXACT_TEXT_OR_ROLE_IDENTITY')
    return hashlib.sha256(canonical([text_sha, role, MODEL, *ROLE_HASHES[role], EFFECTIVE_CONFIG_SHA256])).hexdigest()


def parse_cue(blob):
    """Exact six-key Decimal validation then float32; never coerce/clip/repair."""
    return _cue_array(blob)


def failure_placeholder(role):
    """Local missing-output values, expressly not accepted provider responses."""
    common = {'provider_output_missing': True, 'placeholder_used': True,
              'provider_schema_valid': False, 'provider_output': False}
    if role == 'cue':
        return {**common, 'cue_order': list(CUE_ORDER), 'cues': [0.5] * 6, 'cue_valid': 0}
    if role == 'zero_shot':
        return {**common, 'fake_review_probability': 0.5}
    raise ValueError('UNKNOWN_ROLE')
