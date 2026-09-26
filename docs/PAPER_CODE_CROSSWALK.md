# Paper–code crosswalk

Numbering below follows the current Stage 5.6 manuscript, **PDPL and study
variants** (Section 4), **Experimental design** (Section 5), and **Results and
analysis** (Section 6). Function names refer to this release, not the historical
submission implementation. Paths are relative to the repository root.

## Method and protocol definitions

| Paper location and actual heading | Public files and functions | Identity or verification boundary |
|---|---|---|
| 3.1 Review classification with partially observed labels | `pdpl_frd/canonical_data.py`: `ObservedDataset`, `selected_class_indices`, `prepare_canonical_data`; `scripts/prepare_masks.py`: `prepare_views` | Protocol A observes all genuine and 20% fake labels; Protocol B observes 20% of each class. Remaining labels are -1. Label-view preparation is separate from training. |
| 3.3 Operating points and evaluation protocol | `pdpl_frd/canonical_evaluation.py`: `probabilities`, `validation_analysis`, `exact_macro`; `pdpl_frd/evaluation/metrics.py`: `threshold_from_binding`, `evaluate_scores` | Same restored checkpoint, fixed 0.5 and the validation-selected secondary threshold. Test scoring reads a bound threshold and performs no threshold selection. AP is one average-precision value. |
| 4.1 Framework overview; Algorithm 1 PDPL (text-only) | `pdpl_frd/canonical_a_a3.py`: `PaperSpecEngine.epoch_mining`, `train_step`, `fit`; Protocol B counterpart `pdpl_frd/canonical_b_pdpl.py`: `PaperSpecEngine` | Previous-round reference, five 200-update rounds, observed-only CE, joint losses and round state. Final checkpoint restoration and secondary threshold selection are evaluation operations. |
| 4.2 Text-only semantic and fake-aware branches | `pdpl_frd/canonical_runtime.py`: `CanonicalModel`; `pdpl_frd/model.py`: `MLP`, `TransformerTextEncoder`, `PDPLFakeReviewModel.disentangle`; `pdpl_frd/losses.py`: `disentanglement_loss` | Shared encoder, separate normalized semantic/fake-aware branches; no independent supervised classifier for the private branch. `CanonicalModel` is the construction path; historical direct construction is disabled. |
| 4.3 Previous-round cosine mining and full-basis projection | `pdpl_frd/canonical_math.py`: `candidate_count`, `mine_candidates`, `build_paper_projector`; `PaperSpecEngine.epoch_mining`; `pdpl_frd/model.py`: `apply_projection` | Integer floor quota; mean cosine against K union previous Q; same full reference for SVD; complete left basis/nullspace; no feature subsampling or 4096-row cap. Current Q enters the next round's reference. |
| 4.4 Observed-label CE and reward-calibrated preference | `pdpl_frd/canonical_data.py`: `GroupAwarePairSampler`; `pdpl_frd/losses.py`: `supervised_ce_loss`, `preference_dpo_loss`, `disentanglement_loss`; `pdpl_frd/canonical_math.py`: `paper_calibration`; `PaperSpecEngine.train_step` | Q is a preference loser but remains -1 in CE. RC is instantaneous, detached and unclipped, using core credibility and classifier-head mean-score gradient norms. The classifier parameter scope and epsilon are documented reproduction conventions. |
| 4.5 Natural supervised CE and the replay control | `pdpl_frd/canonical_a_data.py`: `BalancedKnownSampler`; `pdpl_frd/canonical_ce_runtime.py`: `SharedCEModel`; `pdpl_frd/canonical_a_ce.py` and `canonical_b_ce.py`: `CEEngine`; `pdpl_frd/canonical/train.py`: `replay_from_disk` | A1/B1 read only their prepared R/K view and independently draw 16R+16K. A2 replays its corresponding A3 replicate's sealed ordered trajectory without pseudo-label CE. A2 is a combined-mechanism control, not an individual ablation or substitute for A1. |
| 4.6 M1/M2/M3: jointly trained auxiliary classification side heads — M1 | `pdpl_frd/canonical_a_a3.py`: `PaperSpecEngine`; `configs/protocol_a/frozen.json` | Text-only Canonical PDPL, also called A3. |
| 4.6 — M2 statistical vector | `pdpl_frd/auxiliary/heads.py`: `simple_tokenize`, `build_review_signal_features`, `STAT_FEATURE_NAMES` | Exact eight-feature order, definitions, fixed English lexical sets, normalization and empty-text behavior; no fitted feature normalization. |
| 4.6 — M3 ordered numerical cues | `pdpl_frd/auxiliary/cue_cache.py`: `CUE_ORDER`, `_cue_array`, `load_flash_cues`; `prompts/m3_cue_system.txt`, `prompts/m3_cue_user_template.txt`, `prompts/m3_schema.json` | Exact six-dimensional order, finite [0,1] JSON-number validation, exact-text cache binding and validity mask. Numerical evidence is not a label, rationale or hard negative. |
| 4.6 — Side head and optimization | `pdpl_frd/auxiliary/heads.py`: `AuxiliaryLogitHead`; `pdpl_frd/auxiliary/engine.py`: `build_model`, `AuxiliaryEngine` | 8/6→16→1, GELU, 161/129 additional parameters; isolated CPU-RNG initialization, initially zero increment, hard invalid-cue gate. Augmented CE jointly trains core and head. Preference/RC retain the core credibility path. |
| 4.6 — Flash generation and M4; Appendix A LLM generation interface | `pdpl_frd/auxiliary/specification.py`: `load_role_bindings`, `render_payload`, `request_key`, `failure_placeholder`; `configs/auxiliary/flash_effective_request_config.json`; `prompts/m4_zero_shot_system.txt`, `m4_zero_shot_user_template.txt`, `m4_schema.json` | Exact offline Responses payload specification and role identities. No API sender is included. Completed first-pass outputs are not regenerated; placeholders are not valid provider responses. Hosted Flash has no immutable snapshot guarantee. |
| 4.6 — Direct zero-shot M4 | `pdpl_frd/evaluation/zero_shot.py`: `_zero_shot_probability`, `score_domain_analysis`; `pdpl_frd/evaluation/metrics.py`: `shared_zero_shot_identity` | Probability-domain zero-shot output is independent of M3 cues. One predictor per dataset, no seed standard deviation. Validation selection does not sigmoid-transform an already supplied probability. |
| 4.7 Revised-PDPL v1 as a mixed-pool robustness variant | `pdpl_frd/revised_v1_grid_runner.py`: `RevisedEngine.warmup_step`, `revised_mining`, `fit`; `pdpl_frd/revised_v1_math.py`: `capacity`, `select_from_scores`, `select_capacity_gate`; `configs/revised_v1/frozen.json` | Separate Protocol B method: 200-step observed CE warm-up; four 200-step rounds; rho .12/.18/.24/.30; nearest-rank observed-R 95th percentile; >= eligibility; cosine ranking within E; capacity underfill; Q still excluded from CE. |
| 4.8 Method and evidence provenance; Appendix C Historical Legacy evidence and provenance | `docs/METHOD_IDENTITIES.md`, `docs/LEGACY_DIFFERENCES.md`, `manifests/core_source_provenance.json`; historical Legacy Git tag | Legacy results cannot be relabeled as Canonical, Revised, M2 or M3. Public scientific engines remain separate from the old default implementation. |
| 5.1 Datasets and label protocols | `scripts/prepare_data.py`, `pdpl_frd/data_preparation.py`; `scripts/prepare_masks.py`; `pdpl_frd/canonical/public_io.py`: `read_prepared_manifest`, `load_prepared`; `manifests/data_manifest.json`, `split_and_mask_identity.json` | Acquisition is external to the package. Preparation follows recorded preprocessing, stable IDs, splits and masks. Training consumes only hash-bound observed-label views; Revised U loading occurs after step 200. Raw review text is not redistributed here. |
| 5.2 Comparisons and reporting units | `configs/protocol_a/frozen.json`, `configs/protocol_b/frozen.json`, `configs/revised_v1/frozen.json`, `configs/auxiliary/`; `scripts/compare_replicates.py`; `pdpl_frd/controls/reproducibility.py`: `compare_pair` | Two repeated runs check determinism; only replicate_1 supplies primary results. M4 is shared, not three training-seed replicates. A/B evidence is not pooled into one protocol. |
| 5.3 Metrics and operating points | `canonical_evaluation.py`; `pdpl_frd/evaluation/metrics.py`; `scripts/evaluate.py`; `pdpl_frd/evaluation/export.py`: `export_checkpoint` | Final forward dispatch restores CE, warm-up, projected core or additive head as bound. No optimizer, retraining, checkpoint reselection or threshold tuning belongs to final inference. Full-model execution was not part of release preparation. |

## Portable command entry points

| Study identity | Entry point | Configuration and prepared-input boundary |
|---|---|---|
| Protocol A A1 / A2 / A3 | `scripts/train_protocol_a.py --method a1/a2/a3` | `configs/protocol_a/frozen.json`; hash-bound prepared A manifest. A2 additionally requires the corresponding `--replay-source` and pair-level `--replay-gate`. |
| Protocol B B1 / Original B2 | `scripts/train_protocol_b.py --method b1/b2` | `configs/protocol_b/frozen.json`; hash-bound mixed-U B manifest. B1 opens only known_train. |
| Protocol B Revised v1 | `scripts/train_protocol_b.py --method revised_v1` | `configs/revised_v1/frozen.json`; known-only warm-up followed by a checked progressive-view transition. |
| Protocol A M2 / M3 | `scripts/train_auxiliary.py` | `configs/auxiliary/`; same Protocol A prepared inputs and exact statistical/Flash evidence identity. |
| Bound final evaluation | `scripts/evaluate.py` | User-supplied existing checkpoint/input/threshold bindings; explicit forward and metric operations, not a training command. |
| Duplicate-run engineering check | `scripts/compare_replicates.py` | Existing replicate_1/replicate_2 artifacts; exact trajectories, state content and validation logits; does not choose the better replicate. |

These entry points are portable wrappers. They replace project-specific stage
launchers and local file routing; they are not evidence that a full model was
rerun during release preparation. See the README for complete argument lists and
runtime requirements.

## Numerical tables

Run `python scripts/reproduce_paper_tables.py --output build/tables` to produce
CSV/Markdown cell layouts. The script checks source hashes and copies stored
strings; it does not compute metrics, seed means, standard deviations or paired
differences. It does not claim to reproduce journal typography or bold/underline
markup automatically.

| Manuscript table | Exact released source | Script output and filtering |
|---|---|---|
| Table 2 Dataset and protocol statistics | `results/final/dataset_protocol_statistics.csv`, `protocol_observed_counts.csv`; identities in `manifests/dataset_table_identity.json` | `table2_split_statistics.csv/md`, `table2_protocol_composition.csv/md`; current retained split and observed-label counts, not historical totals. The manuscript's explicit language-metadata gap is retained as such. |
| Table 3 Protocol A: core comparison | `results/final/final_test_results_summary.csv` | `table3_protocol_a_core.csv/md`; Protocol A, A1/A2/M1, both operating points and one AP mean/SD pair. |
| Table 4 Protocol A: auxiliary evidence and direct zero-shot Flash | `results/final/final_test_results_summary.csv` | `table4_auxiliary.csv/md`; M1/M2/M3/M4. M4 retains its shared prediction identity and no seed SD. |
| Table 5 Protocol B: mixed-unlabeled-pool prediction | `results/final/final_test_results_summary.csv` | `table5_protocol_b.csv/md`; B1, B2 and Revised-PDPL-v1, without mixing Protocol A. |
| Table 6 BFRD mixed-U candidate diagnostics | `results/final/mining_comparisons.csv` | `table6_bfrd_mining.csv/md`; BFRD replicate_1, all three seeds × four aligned rounds, Original and Revised precision/recall/contamination/hidden-genuine selection. CSVs retain proportions; manuscript percentages are display units, not new metrics. |
| Appendix B, Table B1 Per-seed primary final-test results | `results/final/final_test_results_all.csv` | `appendix_b_primary.csv/md`; exactly 48 replicate_1 rows; dataset/protocol/seed/method, fixed Macro-F1, validation-selected Macro-F1 and AP, at stored decimal precision. M4 is not turned into seeded rows. |

Table 1 is a qualitative positioning table, not an experimental benchmark.
Appendix C's two historical tables are provenance, not additional Canonical
results. The reproduction command does not manufacture or expand either kind.

## Results figures

Run `python scripts/reproduce_paper_figures.py --output build/figures`. Each
figure script emits vector PDF/SVG and a cell-source binding record. Shared
`FrozenPlot.load/value` in `scripts/figures/plot_common.py` checks source identity
and records every decimal-to-plot conversion. Font availability may change
rendering; numerical source identity is separately checked.

| Figure and manuscript location | Script | Existing CSV cells used |
|---|---|---|
| Figure 3, 6.1 Protocol A: asymmetric-label performance | `scripts/figures/plot_figure3.py` | `final_test_results_summary.csv` (E01), `final_test_results_all.csv` (E02): already recorded means/sample SDs plus replicate_1 seed points. |
| Figure 4, 6.2 Protocol B: mixed-pool prediction | `scripts/figures/plot_figure4.py` | E01/E02: B1, Original B2 and Revised v1; no new aggregation. |
| Figure 5, 6.3 Mining diagnostics and Revised-PDPL v1 | `scripts/figures/plot_figure5.py` | `mining_comparisons.csv` (E21), `revised_v1_eligibility_audit.csv` (E22): aligned BFRD diagnostics and unfavorable Amazon/42 rounds 3–4, including E/Q comparison. |
| Figure 6, 6.4 LLM auxiliary evidence | `scripts/figures/plot_figure6.py` | `final_test_llm_comparisons.csv` (E04): stored M3−M1, M3−M2, M2−M1 differences for all seeds. |
| Figure 7, 6.6 Operating-point interpretation | `scripts/figures/plot_figure7.py` | `final_test_core_comparisons.csv` (E03), E04: stored fixed-Macro-F1 and AP differences. The single panel-(c) label is distinct from its two legend entries. |

E21/E22 are **post-run training-pool diagnostics**, not test metrics. Rounds are
repeated observations within a run, not independent replicates. Figures retain
unfavorable cases and do not convert descriptive directions into significance or
causal claims. Figures 1–2 are conceptual artwork, outside this numerical-plot
reproduction command.

## Source preservation and verification scope

- `manifests/core_source_provenance.json` records original module hashes, matching
  pre-existing evidence-seal identities, exact extracted symbols and public
  packaging changes. Canonical/CE/Revised mathematical functions and engine
  bodies are preserved; historical direct construction and an unused Legacy
  calibrator are not public defaults.
- `manifests/auxiliary_source_identity.json` binds the auxiliary extractor, head,
  training symbols and request/cache specifications. Portable path wrappers are
  distinguished from exact scientific implementations.
- `manifests/model_tokenizer_identity.json`, `initialization_identity.json`,
  `protocol_registry.json`, and `split_and_mask_identity.json` bind model,
  initialization, protocol and input identities. They do not distribute model
  weights, checkpoints, raw review text, or raw provider responses.
- `manifests/result_source_index.json`, `dataset_table_identity.json`, and
  `figure_code_identity.json` bind the released numerical evidence and plotting
  sources. Existing result cells are not recalculated from predictions by the
  table/figure scripts.
- CPU tests under `tests/unit/` and `tests/synthetic/` exercise invented fixtures:
  floor quota, previous-Q timing, full SVD, CE masking, instantaneous RC, Revised
  gate/budget, feature/schema order, threshold rules, input isolation and toy
  checkpoint restoration. These tests are not paper performance evidence or a
  claim of full GPU/environment equivalence.
- Exact reproduction of hosted Flash outputs requires the first-pass cache and
  its identities. The request specification alone cannot pin a mutable provider
  model. Access to licensed text, cache artifacts and large model/checkpoint
  files is governed separately; their public availability is not implied by this
  crosswalk.
