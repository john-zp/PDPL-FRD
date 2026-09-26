"""CPU synthetic contract tests; no research data, model weights or API calls."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from pdpl_frd.auxiliary.heads import AuxiliaryLogitHead, build_review_signal_features, simple_tokenize, CUE_KEYS
from pdpl_frd.auxiliary.specification import load_role_bindings, render_payload, request_key, parse_cue, failure_placeholder
from pdpl_frd.auxiliary.cue_cache import CueCacheError, ROLE_HASHES
from pdpl_frd.evaluation.zero_shot import _zero_shot_probability


@pytest.mark.parametrize('method,dim,count', [('M2', 8, 161), ('M3', 6, 129)])
def test_topology_initialization_and_rng(method, dim, count):
    before = torch.get_rng_state().clone()
    head = AuxiliaryLogitHead(method, 42)
    assert torch.equal(before, torch.get_rng_state())
    assert sum(p.numel() for p in head.parameters()) == count
    assert [type(m) for m in head.children()] == [nn.Linear, nn.GELU, nn.Linear]
    assert head.activation.approximate == 'none'
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        expected = nn.Linear(dim, 16, dtype=torch.float32, device='cpu')
    assert torch.equal(head.hidden.weight, expected.weight)
    assert float(head.hidden.weight.detach().abs().max()) <= 1 / math.sqrt(dim)
    assert all(torch.count_nonzero(p) == 0 for p in (head.hidden.bias, head.output.weight, head.output.bias))
    core = torch.tensor([-1., 0., 2.], dtype=torch.float32)
    cues = torch.full((3, dim), 0.5, dtype=torch.float32)
    valid = torch.tensor([1., 0., 1.]) if method == 'M3' else None
    assert torch.equal(head.augment(core, cues, valid), core)


def test_invalid_cue_gate_blocks_value_and_gradient():
    head = AuxiliaryLogitHead('M3', 42)
    with torch.no_grad():
        head.output.weight.fill_(0.25)
        head.output.bias.fill_(2.)
    cues = torch.full((2, 6), 0.5)
    value = head(cues, torch.tensor([0., 1.]))
    assert value[0] == 0 and value[1] != 0
    value[0].backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) == 0 for p in head.parameters())


def test_joint_ce_keeps_core_gradient_and_optimizer_sidehead():
    head = AuxiliaryLogitHead('M3', 42)
    core = nn.Linear(3, 1)
    optimizer = torch.optim.AdamW(list(core.parameters()) + list(head.parameters()), lr=2e-5, weight_decay=.01)
    assert {id(p) for g in optimizer.param_groups for p in g['params']} == {id(p) for p in [*core.parameters(), *head.parameters()]}
    head.augment(core(torch.ones(2, 3)).squeeze(-1), torch.full((2, 6), .5), torch.ones(2)).sum().backward()
    assert all(p.grad is not None for p in core.parameters())
    assert all(p.grad is not None for p in head.parameters())


def test_m2_exact_values_order_lexicons_and_empty_rule():
    text = 'PERFECT! maybe? Received receivedness'
    assert simple_tokenize(text) == ['perfect', '!', 'maybe', '?', 'received', 'receivedness']
    expected = np.asarray([[6 / 256, 1 / len(text), 1 / len(text), 8 / len(text), 1, 1 / 6, 1 / 6, 1],
                           [1 / 256, 0, 0, 0, 0, 0, 0, 0],
                           [1 / 256, 0, 0, 0, 0, 0, 0, 0]], dtype=np.float32)
    np.testing.assert_array_equal(build_review_signal_features([text, '', '   ']), expected)
    assert build_review_signal_features(['Word ' * 300])[0, 0] == 1
    # Non-string conversion is the inherited implementation rule, not an LLM cue.
    np.testing.assert_array_equal(build_review_signal_features([None]), build_review_signal_features(['None']))


def test_exact_prompt_schema_identity_and_request_is_text_only():
    roles = load_role_bindings()
    dummy = 'A notebook is on the desk. কাল্পনিক পরীক্ষার বাক্য।'
    for role in roles:
        payload = render_payload(dummy, role, roles)
        assert payload['model'] == 'deepseek-flash'
        assert payload['temperature'] == 0 and payload['reasoning'] == {'effort': 'none'}
        assert payload['tools'] == [] and payload['tool_choice'] == 'none'
        assert payload['max_output_tokens'] == (256 if role == 'cue' else 64)
        assert json.loads(payload['input'][0]['content']) == {'review_text': dummy}
        assert set(payload) == {'model', 'reasoning', 'temperature', 'tools', 'tool_choice', 'instructions', 'input', 'text', 'max_output_tokens'}
        assert 'strict' not in payload['text']['format']  # Frozen provider field omission, strict local validation.
        assert hashlib.sha256(roles[role]['system'].encode()).hexdigest() == ROLE_HASHES[role][0]
    text_hash = hashlib.sha256(dummy.encode()).hexdigest()
    assert request_key(text_hash, 'cue') != request_key(text_hash, 'zero_shot')
    assert request_key(text_hash, 'cue') != request_key(hashlib.sha256((dummy + ' ').encode()).hexdigest(), 'cue')


def test_m3_exact_six_dimension_order_and_no_repairs():
    values = {name: (index + 1) / 10 for index, name in enumerate(CUE_KEYS)}
    result = parse_cue(json.dumps(dict(reversed(list(values.items())))))
    np.testing.assert_array_equal(result, np.asarray([.1, .2, .3, .4, .5, .6], dtype=np.float32))
    assert result.dtype == np.float32 and not result.flags.writeable
    for bad in [True, '0.1', -0.1, 1.1, float('nan'), float('inf')]:
        invalid = {**values, CUE_KEYS[0]: bad}
        with pytest.raises(CueCacheError): parse_cue(json.dumps(invalid))
    with pytest.raises(CueCacheError): parse_cue('```json\n' + json.dumps(values) + '\n```')
    with pytest.raises(CueCacheError): parse_cue(json.dumps({**values, 'rationale': 'not allowed'}))
    with pytest.raises(CueCacheError): parse_cue(json.dumps(values)[:-1] + ',"deception_likelihood":0.1}')


def test_failure_placeholder_is_not_a_provider_response():
    cue = failure_placeholder('cue')
    assert cue['cues'] == [0.5] * 6 and cue['cue_valid'] == 0
    assert cue['provider_output_missing'] and cue['placeholder_used'] and not cue['provider_schema_valid']
    assert failure_placeholder('zero_shot')['fake_review_probability'] == 0.5
    assert _zero_shot_probability('{"fake_review_probability":0.125}') == .125
    for blob in ['{"fake_review_probability":"0.125"}', '{"fake_review_probability":true}',
                 '{"fake_review_probability":1.01}', '{"fake_review_probability":0.1,"label":1}']:
        with pytest.raises(ValueError): _zero_shot_probability(blob)


def test_source_identity_byte_copies():
    root = Path(__file__).resolve().parents[2]
    identity = json.loads((root / 'manifests/auxiliary_source_identity.json').read_bytes())
    for entry in identity['sources']:
        assert hashlib.sha256((root / entry['release_path']).read_bytes()).hexdigest() == entry['release_sha256']
        if entry['whole_file_identical']:
            assert entry['release_sha256'] == entry['research_source_sha256']
