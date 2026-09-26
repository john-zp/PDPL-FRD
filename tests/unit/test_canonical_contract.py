"""CPU math/identity tests on invented tensors only; no paper data or metrics."""
from types import SimpleNamespace
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from pdpl_frd.canonical_math import candidate_count, mine_candidates, build_paper_projector, paper_calibration
from pdpl_frd.canonical_data import ObservedDataset, GroupAwarePairSampler
from pdpl_frd.canonical_a_data import BalancedKnownSampler
from pdpl_frd.canonical_a_a3 import PaperSpecEngine
from pdpl_frd.canonical_runtime import CanonicalModel
from pdpl_frd.canonical_ce_runtime import SharedCEModel
from pdpl_frd.losses import supervised_ce_loss
from pdpl_frd.revised_v1_math import capacity, select_from_scores


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_dim = 4
        self.embedding = nn.Embedding(20, 4)
    def forward(self, input_ids, attention_mask=None, **kwargs):
        return self.embedding(input_ids).mean(1)


@pytest.mark.parametrize("epoch,n,expected", [(1, 9, 0), (2, 9, 1), (5, 9, 2), (5, 20, 6)])
def test_floor_quota(epoch, n, expected):
    assert candidate_count(epoch, n) == expected


def test_mean_cosine_and_stable_original_row_tie():
    u = torch.tensor([[1., 0.], [1., 0.], [0., 1.]])
    ref = torch.tensor([[1., 0.], [0., 1.]])
    selected, scores = mine_candidates(u, ref, np.array([8, 3, 6]), 5, 5)
    assert selected.size == 0  # floor(.3 * 3) rather than round
    _, scores = mine_candidates(u, ref, np.array([8, 3, 6]), 1, 1)
    assert np.array_equal(scores, np.array([.5, .5, .5], dtype=np.float32))
    selected, _ = mine_candidates(torch.cat([u, u]), ref, np.array([8, 3, 6, 10, 11, 12]), 5)
    assert selected.tolist() == [3]


def test_full_svd_keeps_nullspace_and_all_4097_rows():
    small = torch.eye(7)[:2]
    p, info = build_paper_projector(small, threshold=0.)
    assert p.shape == (7, 7) and info["rank"] == 2 and info["retained_dimension"] == 5
    assert info["svd_full_matrices"] is True
    assert torch.allclose(p @ p, p)
    large = torch.ones(4097, 2)
    _, info = build_paper_projector(large)
    assert info["num_fake_features"] == 4097
    assert info["feature_subsampling"] is False


def test_previous_q_is_shared_reference_and_current_q_waits(tmp_path):
    view = ObservedDataset(tuple("r" + str(i) for i in range(22)), ("dummy",) * 22,
                           (("all",),) * 22, (0, 1) + (-1,) * 20)
    engine = object.__new__(PaperSpecEngine)
    engine.q = np.array([20], dtype=np.int64)
    engine.data = SimpleNamespace(train=view)
    engine.math = {"projection_xi": 3.}
    engine.common = {"epochs": 5}
    engine.output, engine.global_step = tmp_path, 0
    calls = []
    def features(rows):
        calls.append(rows.copy())
        return torch.tensor([[1., 0.] if int(i) == 1 else ([0., 1.] if int(i) == 20 else ([1., 1.] if int(i) == 2 else [-1., 0.])) for i in rows])
    engine.fake_features = features
    record = engine.epoch_mining(1)
    assert calls[0].tolist() == [1, 20]
    assert record["reference_indices"] == [1, 20]
    assert record["projection_source"] == "K_union_previous_Q"
    q = engine.q.copy()
    assert q.tolist() == [2]
    record2 = engine.epoch_mining(2)
    assert record2["reference_indices"] == np.union1d([1], q).tolist()
    assert record2["previous_Q"] == q.tolist()


def test_q_is_preference_loser_but_ce_gradient_is_zero():
    view = ObservedDataset(("r", "k", "q"), ("a", "b", "c"),
                           (("rgroup",), ("other",), ("rgroup",)), (0, 1, -1))
    winner, loser = GroupAwarePairSampler(view, 42).sample([2])
    assert set(winner.tolist()) == {0} and set(loser.tolist()) == {2}
    logit = torch.tensor([0.2, -0.3, 4.], requires_grad=True)
    loss = supervised_ce_loss(logit, torch.tensor([0, 1, -1]))
    loss.backward()
    assert logit.grad[2].item() == 0
    assert logit.grad[0].item() != 0 and logit.grad[1].item() != 0


def test_instantaneous_rc_preserves_scores_and_rescales_gradients():
    head = nn.Linear(2, 1, bias=False)
    w = head(torch.tensor([[1., 0.], [1., 0.]])).squeeze(-1)
    l = head(torch.tensor([[0., 4.], [0., 4.]])).squeeze(-1)
    wr, lr, info = paper_calibration(w, l, 1., head.parameters())
    assert torch.allclose(wr, w) and torch.allclose(lr, l)
    assert info["alpha"] == pytest.approx(2.)
    assert info["alpha_inverse"] == pytest.approx(.5)
    assert not info["ema"] and not info["alpha_clipping"]
    assert all(p.grad is None for p in head.parameters())
    grad = torch.autograd.grad(wr.mean() - lr.mean(), head.weight)[0]
    assert torch.allclose(grad, torch.tensor([[2., -2.]]))


def test_shared_initialization_and_private_isolation():
    before = torch.random.get_rng_state().clone()
    pdpl = CanonicalModel(TinyEncoder, 4, .1, 42)
    ce = SharedCEModel(TinyEncoder, 4, .1, 42)
    assert pdpl.initialization_hashes()["shared_path_sha256"] == ce.initialization_hashes()["shared_path_sha256"]
    assert torch.equal(before, torch.random.get_rng_state())
    assert pdpl.initialization_hashes()["private_pdpl_sha256"]


def test_balanced_ce_never_accepts_u_and_sampler_is_continuous():
    known = ObservedDataset(("r", "k"), ("x", "y"), (("all",),) * 2, (0, 1))
    a, b = BalancedKnownSampler(known, 2024), BalancedKnownSampler(known, 2024)
    assert np.array_equal(a.sample(), b.sample())
    assert a.sample().tolist() == [0] * 16 + [1] * 16
    assert a.steps == 2
    bad = ObservedDataset(("r", "k", "u"), ("x", "y", "z"), (("all",),) * 3, (0, 1, -1))
    with pytest.raises(ValueError): BalancedKnownSampler(bad, 42)


def test_revised_capacity_nearest_rank_boundary_underfill():
    assert [capacity(j, 100) for j in range(1, 5)] == [12, 18, 24, 30]
    r = np.zeros(20, dtype=np.float32)
    u = np.full(100, -1., dtype=np.float32); u[:2] = 0.
    score = np.arange(100, dtype=np.float32)
    decision = select_from_scores(r, u, np.arange(100), score, 1)
    assert decision["quantile_rank"] == 19 and decision["tau"] == .5
    assert decision["eligible_indices"].tolist() == [0, 1]
    assert decision["selected_ranked_indices"].tolist() == [1, 0]
    assert decision["capacity"] == 12 and decision["selected_count"] == 2
    assert decision["alpha_gate"] == .05
    u[:] = -1.
    empty = select_from_scores(r, u, np.arange(100), score, 1)
    assert empty["selected_count"] == 0 and empty["tau"] == .5


def test_revised_config_has_one_warmup_four_rounds_no_extra_budget():
    config = json.loads((Path(__file__).resolve().parents[2] / "configs/revised_v1/frozen.json").read_text())
    spec = config["revised_v1"]
    assert spec["warmup"]["steps"] == 200
    assert spec["joint"]["steps"] == 800
    assert spec["capacity_schedule"]["rho"] == [.12, .18, .24, .3]
    assert spec["capacity_schedule"]["completed_optimizer_steps_before_mining"] == [200, 400, 600, 800]
    assert config["common_config"]["total_optimizer_steps"] == 1000


def test_all_public_configs_bind_same_common_math_evaluation():
    from pdpl_frd.canonical.train import config_for
    for line, revised in [("A",False),("B",False),("B",True)]:
        config=config_for(line,revised)
        assert config["common_config"]["total_optimizer_steps"]==1000
        assert config["evaluation"]["ap_definition"]=="sklearn_average_precision_score"
