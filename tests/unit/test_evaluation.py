"""Threshold and metric definition tests use only tiny synthetic arrays."""
from fractions import Fraction
import numpy as np
import pytest
from pdpl_frd.canonical_evaluation import validation_analysis, probabilities, operating_metrics, exact_macro, confusion
from pdpl_frd.evaluation.zero_shot import score_domain_analysis
from pdpl_frd.evaluation.metrics import evaluate_scores, shared_zero_shot_identity, threshold_from_binding
from pdpl_frd.evaluation.prepare import validate_text_view, validate_numeric_cues
from pdpl_frd.auxiliary.heads import CUE_KEYS


@pytest.mark.parametrize('scores,labels', [([.2,.4,.8,.9], [0,1,0,1]), ([.5,.5,.5,.5], [0,1,0,1]),
                                         ([0.,1.,1.,0.], [1,0,1,0]), ([.3,.3,.7,.7], [0,1,0,1])])
def test_threshold_exact_candidates_and_tie_rule(scores, labels):
    scores, labels = np.array(scores), np.array(labels)
    result = score_domain_analysis(labels, scores)
    candidates = np.unique(np.r_[0., .5, scores, np.nextafter(scores.max(), np.inf)])
    expected = min(candidates, key=lambda t: (-exact_macro(confusion(labels, scores, t)), abs(t-.5), t))
    assert result['selected_threshold'] == expected
    assert result['candidates'] == candidates.tolist()
    assert result['tie_break'] == ['nearest_threshold_to_0.5', 'smaller_threshold']
    assert result['selection_split'] == 'validation'


def test_stable_logit_transform_and_probability_domain_equivalence():
    logits = np.array([-1e3, -2., 0., 2., 1e3])
    labels = np.array([0,0,1,0,1])
    scores = probabilities(logits)
    assert np.isfinite(scores).all() and scores[0] == 0 and scores[-1] == 1
    assert validation_analysis(labels, logits) == score_domain_analysis(labels, scores)


def test_exact_confusion_and_rrpr_ap_once_without_test_threshold_search():
    scores, labels = [.1,.4,.8,.9], [0,1,0,1]
    binding = {'validation_selected_threshold_hex': (.4).hex(), 'selection_split': 'validation'}
    report = evaluate_scores(labels, scores, binding)
    fixed = report['operating_points']['fixed_0_5']
    assert fixed['confusion_matrix'] == {'tp':1,'fp':1,'fn':1,'tn':1}
    assert fixed['macro_f1'] == .5 and fixed['fake_f1'] == .5 and fixed['rrpr'] == .5
    assert report['ap'] == pytest.approx(5/6)
    assert not report['threshold_selection_performed']
    assert all('ap' not in point for point in report['operating_points'].values())
    assert report['operating_points']['validation_selected']['threshold'] == .4


def test_all_negative_sentinel_and_validation_only_provenance():
    sentinel = np.nextafter(1., np.inf)
    assert threshold_from_binding({'validation_selected_threshold_hex': sentinel.hex(), 'selection_split': 'validation'}) == sentinel
    with pytest.raises(ValueError):
        threshold_from_binding({'validation_selected_threshold_hex': (.5).hex(), 'selection_split': 'test'})
    assert exact_macro({'tp':0,'fp':0,'fn':2,'tn':2}) == Fraction(1,3)


def test_m4_no_seed_pseudoreplication():
    value = shared_zero_shot_identity('amazon_cg_or')
    assert value['seed'] is None and value['seed_standard_deviation'] is None
    for seed in (42,2024,2025):
        with pytest.raises(ValueError): shared_zero_shot_identity('amazon_cg_or', seed=seed)


@pytest.mark.parametrize('labels,scores', [([0,0],[.1,.2]), ([0,1],[float('nan'),.2]), ([0,1],[.1,1.1]), ([],[])])
def test_invalid_threshold_inputs_fail_closed(labels, scores):
    with pytest.raises(ValueError): score_domain_analysis(labels, scores)


def test_label_free_preparation_view_preserves_exact_strings():
    value = {'sample_ids': ['synthetic:a', 'synthetic:b'], 'texts': ['  A notebook.  ', 'কাল্পনিক বাক্য।']}
    assert validate_text_view(value) == (value['sample_ids'], value['texts'])
    with pytest.raises(ValueError): validate_text_view({**value, 'labels': [0,1]})
    with pytest.raises(ValueError): validate_text_view({'sample_ids': ['a','a'], 'texts': ['x','y']})


def test_numeric_m3_preparation_checks_exact_ids_order_and_placeholder():
    value = {'sample_ids': ['synthetic:a', 'synthetic:b'], 'cue_order': list(CUE_KEYS),
             'cues': [[0.1,0.2,0.3,0.4,0.5,0.6], [0.5]*6], 'cue_valid': [1,0]}
    out = validate_numeric_cues(value, value['sample_ids'])
    assert out['llm_cues'].shape == (2,6) and out['llm_cues'].dtype == np.float32
    np.testing.assert_array_equal(out['llm_valid'], np.array([1.,0.], dtype=np.float32))
    with pytest.raises(ValueError): validate_numeric_cues(value, list(reversed(value['sample_ids'])))
    with pytest.raises(ValueError): validate_numeric_cues({**value, 'cue_order': list(reversed(CUE_KEYS))}, value['sample_ids'])
    with pytest.raises(ValueError): validate_numeric_cues({**value, 'cues': [[.1]*6,[.2]*6]}, value['sample_ids'])
