# Method identities

The public default is **Canonical Original Paper-Spec PDPL**. The historical
submission implementation is preserved under the Legacy Git tag, not selected
by any current training command. No public entry point silently loads it.

| Identity | Supervision and purpose | Public implementation |
|---|---|---|
| Protocol A, A1 | All genuine and 20% fake observed; independent CE on R union K only | `canonical_a_ce.CEEngine`; `controls` |
| Protocol A, A2 | Replicate-matched replay of A3 exposure; CE observed labels only | `canonical_a_ce.CEEngine`; `canonical.train.replay_from_disk` |
| Protocol A, A3 / M1 | Canonical text-only PDPL | `canonical_a_a3.PaperSpecEngine` |
| Protocol B, B1 | 20% of each class observed; independent known-only CE | `canonical_b_ce.CEEngine` |
| Protocol B, Original B2 | Same mixed-U protocol, unchanged Canonical learning rule | `canonical_b_pdpl.PaperSpecEngine` |
| Protocol B, Revised v1 | 200-step CE warm-up and genuine-tail eligibility/capacity variant | `revised_v1_grid_runner.RevisedEngine` |
| Protocol A, M2 | Canonical specification plus statistical additive classification side head | `auxiliary` |
| Protocol A, M3 | Same architecture family, genuine Flash numerical evidence | `auxiliary` |
| M4 | Shared direct zero-shot Flash predictor, not a trainable seed replicate | `auxiliary`, `evaluation` |

## Canonical computation

Each of five rounds is 200 AdamW updates. At round t, both the mean-cosine mining
reference and SVD input are K union Q from the **previous** round. The candidate
count is `floor(3*t*len(U)/(10*5))`, computed with integers. The full normalized
fake-feature matrix is used: no 4096-row truncation or subsampling. Full left
basis directions with singular values at most 3 are retained, including the
nullspace. The projection residual is 0.5.

Current Q enters preference losers and becomes a reference only next round.
It keeps observed label -1 and is excluded from CE. Genuine R winners and K or
Q losers use the original group-aware sampler. Preference beta is 1; CE,
preference and disentanglement weights are 1, 1 and 0.05. Calibration is the
instantaneous Paper-Spec rule with detached scale and reciprocal, epsilon 1e-12,
classifier-head gradient norms, no EMA and no clipping. The classifier-head
choice is a documented reproduction convention where the paper was underspecified.

## Controls

Known-only CE reads a separate prepared view with no U records. It uses uniform
replacement sampling of 16 genuine then 16 fake rows, its own continuous
RandomState(seed), no group matching, and one mixed-batch forward. Shared encoder,
semantic path and classifier initialization follows the same isolated CPU-RNG
construction protocol as PDPL. A1/B1 do not read an A3 trajectory or weights.

A2 must use A3 replicate_i's completed, hash-bound sampling trajectory with an
exact determinism PASS gate. It never generates or crosses trajectories. U
remains masked. A2 is a combined-mechanism control conditional on exposure, not
an independent baseline or an individual-component ablation.

## Revised v1

Steps 1–200 use only observed-label balanced CE. The private fake branch receives
no direct update; Q is empty; projection/preference/calibration/disentanglement
are not evaluated. U is opened only after the step-200 boundary.

Four 200-update joint rounds begin after steps 200/400/600/800 with capacities
rho = 0.12/0.18/0.24/0.30. The projected current classification path scores R and
U; tau is nearest-rank empirical 95th percentile of observed R probabilities.
Eligibility is `p_fake >= tau`. Original mean-cosine ranks only eligible records.
Selection is `min(capacity, eligible_count)`; underfill and empty Q are allowed.
No lowering tau, pseudo-label CE, alternative score or weighting is implemented.

## Evaluation and reproducibility boundary

The checkpoint is the earliest maximum validation Macro-F1 at threshold 0.5,
with its matching projector restored after the budget. The mandatory secondary
threshold is selected only from validation using exact rational Macro-F1,
nearest-to-0.5 then smaller-threshold ties. AP is average precision, one value
per continuous prediction vector, never AP at a threshold. Test execution is
separate from training. A fresh run does not overwrite existing output.

Release tests use only invented CPU tensors and fixtures. They are not paper
performance evidence, bitwise GPU reproduction, or an authorization to reopen
the completed research development process. Model files and runtime versions
must match the recorded identity for an exact reproduction claim.
