"""Invented small CPU tensors exercise one joint step and one warm-up step.

These are unit fixtures, not model training, inference, or performance evidence.
No transformers, download, review text, test split, or API is used.
"""
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from pdpl_frd.canonical_data import ObservedDataset
from pdpl_frd.canonical_runtime import CanonicalModel
from pdpl_frd.canonical_a_a3 import PaperSpecEngine
from pdpl_frd.revised_v1_grid_runner import RevisedEngine
from pdpl_frd.reproducibility import state_sha256


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.output_dim=4; self.embedding=nn.Embedding(20,4)
    def forward(self, input_ids, **unused):
        return self.embedding(input_ids).mean(1)


class Tokens:
    def __init__(self, view):
        self.labels=torch.tensor(view.observed_labels)
        self.ids=torch.arange(len(view))[:, None].repeat(1,2)
    def batch(self, rows, device):
        return {"input_ids":self.ids[torch.as_tensor(rows)].to(device)}


def fixture(tmp_path, revised=False):
    labels=(0,0,1,1) if revised else (0,0,1,1,-1,-1,-1,-1)
    v=ObservedDataset(tuple("s"+str(i) for i in range(len(labels))), ("synthetic",)*len(labels), (("all",),)*len(labels),labels)
    d=SimpleNamespace(train=v, valid=v,mask={"dataset":"amazon_cg_or","seed":42,"line":"B"},original_indices=tuple(range(len(v))))
    m=CanonicalModel(TinyEncoder,4,0.,42)
    common={"learning_rate":2e-5,"weight_decay":.01,"epochs":5,"pairs_per_step":16,"evaluation_batch_size":32,"hidden_dim":4,"max_grad_norm":1.}
    math={"projection_xi":3.,"projection_delta":.5,"preference_beta":1.,"lambda_ce":1.,"lambda_pref":1.,"lambda_dis":.05}
    t=Tokens(v)
    if revised:
        config={"common_config":common,"paper_spec_math":math,"identity":{"dataset":"amazon_cg_or","seed":42,"line":"B"}}
        e=RevisedEngine(m,t,t,d,config,tmp_path,"replicate_1",{},"cpu",lambda *a: (_ for _ in ()).throw(AssertionError("U callback must not execute")),None)
    else: e=PaperSpecEngine(m,t,t,d,common,math,tmp_path,"replicate_1",{},"cpu")
    return e


def test_tiny_canonical_joint_step_is_repeatable(tmp_path):
    hashes=[]
    for k in range(2):
        folder=tmp_path/str(k);folder.mkdir()
        e=fixture(folder)
        e.epoch_mining(5)
        assert e.projector.shape==(4,4)
        sample, loss=e.train_step(5,1)
        assert e.global_step==1
        assert sample["ce_mask"]==[v>=0 for v in sample["observed_targets"]]
        assert loss["RC"]["ema"] is False
        hashes.append(state_sha256(e.model.state_dict()))
    assert hashes[0]==hashes[1]


def test_tiny_warmup_does_not_touch_private_or_u(tmp_path):
    e=fixture(tmp_path,revised=True)
    before=e.model.initialization_hashes()["private_pdpl_sha256"]
    sample, stats=e.warmup_step(1)
    assert sample["observed_targets"]==[0]*16+[1]*16
    assert stats["private_gradients_none"]
    assert stats["private_optimizer_state_entries"]==0
    assert e.model.initialization_hashes()["private_pdpl_sha256"]==before
    assert e.projector is None and len(e.q)==0
    assert e.global_step==1


def test_synthetic_one_step_checkpoint_restoration(tmp_path):
    # Only invented tensors; reduced fixture budget is not a public config.
    import json
    output=tmp_path/"run"
    e=fixture(output)
    valid=ObservedDataset(("v0","v1"),("dummy","dummy"),(("all",),)*2,(0,1))
    e.data.valid=valid;e.valid=Tokens(valid)
    e.data.mask["mask_sha256"]="synthetic_fixture"
    e.context={"source_hashes":{},"execution_scope":"synthetic_CPU_fixture"}
    e.common.update(epochs=1,optimizer_steps_per_epoch=1,total_optimizer_steps=1)
    e.fit()
    completion=json.loads((output/"completion.json").read_text())
    assert completion["optimizer_steps"]==1 and completion["test_exported"] is False
    checkpoint=torch.load(output/"best.pt",map_location="cpu",weights_only=False)
    assert state_sha256(e.model.state_dict())==checkpoint["state"]["model_sha256"]
    assert state_sha256(e.projector)==checkpoint["state"]["projector_sha256"]
    assert np.array_equal(np.load(output/"best_validation_logits.npy"),np.load(output/"epoch_1_validation_logits.npy"))
