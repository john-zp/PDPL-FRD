# Executed research sources

This directory contains selected, unchanged local source files from the completed research packages. `SOURCE_MANIFEST.json` records each original research-relative location, SHA-256, byte count, and the stored package or run-manifest binding where available. These are local source checks; the current remote server has not been verified. No training, model inference, provider request, or metric recomputation was performed for this release.

The repository-root `pdpl_frd` package provides the existing portable September interfaces for Amazon CG/OR and BFRD. Its 16 original/release hash entries were checked against the locally frozen October core, including eight byte-identical modules and 19 matching named scientific AST symbols. The auxiliary `build_model` and `AuxiliaryEngine` symbols also match. The root adapters retain their declared two-dataset and Protocol A auxiliary scope.

The source snapshots below preserve the research entrypoints and their dependencies. Their recorded execution contracts refer to prepared data, masks, cues, model snapshots, manifests, and selected checkpoints that are not distributed here. They are not standalone fresh-clone commands until those inputs and filesystem bindings are supplied. Changing a path binding or manifest is packaging work and must not silently change a scientific configuration.

| Paper method | Source and executed interface | Verified scope |
|---|---|---|
| M1 / canonical PDPL, Protocol A/B | `core/runner/frozen/pdpl_frd/canonical_a_a3.py:PaperSpecEngine`, `canonical_b_pdpl.py:PaperSpecEngine`; original Amazon seed-42 runner in `canonical_runner.py` | Original two-dataset engines and the frozen core used by Ott/DIFrauD |
| CE-known-label-balanced / CE-replay | `canonical_a_ce.py:CEEngine` / `ReplayCursor`; `canonical_b_ce.py:CEEngine` | Separate known-only views; replay requires the corresponding completed canonical trajectory |
| PDPL-WGM | `revised_v1_grid_runner.py:RevisedEngine` and `revised_v1_math.py` | Historical source name remains Revised-v1; 200 CE warm-up updates plus four gated joint rounds |
| M2 / M3 | `auxiliary_m2/code/extension_worker.py`, `auxiliary_m3/code/extension_worker.py`; unchanged `train_runner.py:AuxiliaryEngine` and `auxiliary.py:AuxiliaryLogitHead` | Executed October Ott/DIFrauD Protocol A snapshots; the root portable auxiliary interface covers Amazon/BFRD Protocol A |
| USB PseudoLabel | `usb/pseudolabel_engine.py:PseudoLabelEngine`, `usb/pseudolabel_inputs.py` | Four datasets, Protocol A/B, matched RoBERTa adapter |
| Four mechanism ablations | `mechanism/src/engines/mechanism_engine.py:MechanismEngine` and `make_model` | `no_mining`, `no_disentanglement`, `no_preference_loss`, `no_reward_calibration` |
| M4 / Few-shot LLM | `llm/api_adapter/api_generate.py:render_payload`; `llm/continuous/production_api.py` | Shared zero-shot M4 and separate fixed four-shot predictors; exact prompts and schemas under `llm/api_adapter/prompts` |
| Direct LLM evaluation | `llm/evaluation/direct_llm_evaluation.py`, `frozen_probability_rule.py` | Validation threshold selection in the probability domain; frozen test execution is separate |

## Exact entrypoint argument schemas

These show the original interfaces, not ready-to-run reproduction commands. Replace metavariables only with matching authenticated inputs; a SHA-256 is the hash of that supplied manifest or package, not an arbitrary value.

```text
python core/runner/scope_adapter.py run-one --job-id <trajectory-id> --package-sha256 <package-sha256>
python core/runner/scope_adapter.py gate-pair --configuration-id <configuration-id> --package-sha256 <package-sha256>
python auxiliary_m2/code/extension_worker.py --job-index <0..11> --manifest-sha256 <training-manifest-sha256>
python auxiliary_m3/code/extension_worker.py --job-index <0..11> --manifest-sha256 <training-manifest-sha256>
python mechanism/src/runtime/supplement_worker.py --job-id <trajectory-id> --package-sha256 <package-sha256>
python llm/api_adapter/api_generate.py --plan <bound-plan.json> --phase <phase>
python llm/continuous/production_api.py --contract <generation-contract.json> --plan <bound-plan.json> --phase <phase> --concurrency 8
python llm/evaluation/m2_formal_test.py run --stage <bound-M2-stage> --contract <evaluation-contract.json>
python llm/evaluation/m3_formal_test.py seal --stage <bound-M3-stage> --contract <evaluation-contract.json>
python llm/evaluation/m3_formal_test.py run --stage <bound-M3-stage> --contract <evaluation-contract.json>
python usb/evaluation/supplement_test.py seal --scope <bound-USB-scope> --runtime-file <runtime.json> --method pseudolabel
python usb/evaluation/supplement_test.py run --scope <bound-USB-scope> --runtime-file <runtime.json> --method pseudolabel
python llm/evaluation/direct_llm_evaluation.py freeze --plan <evaluation-plan.json> --output <new-output-directory>
python llm/evaluation/direct_llm_evaluation.py score --plan <evaluation-plan.json> --output <same-frozen-output-directory>
```

`scope_adapter.py` also accepts `plan`, `verify-preparation`, and `run-all`. Its October method keys are A1, A2, M1, B1, B2, and Revised_v1. Use the supplied grid's exact trajectory identifier. Both auxiliary workers and the mechanism worker accept `--check`, which loads model/input metadata and is not a dependency-free command. The concurrent generator accepts `--dry-run`, which still requires all bound plans and contracts.

USB training has a Python interface rather than a separate published CLI: construct `PseudoLabelEngine(model, known_tokens, unlabeled_tokens, validation_tokens, known_view, unlabeled_view, validation_view, common, context, replicate, output, device, audit)` and call `fit()`. Its imports require the `pdpl_frd` package from `core/runner/frozen` or the verified repository-root public package. The caller must provide separate observed and hidden-label-masked U views and preserve the recorded sampler, optimizer, and evaluation contract.

## Required bindings and portability

- Core execution expects its original package-relative configuration, grid, input manifests, runtime/model identity, and output layout. The copied `scope_adapter.py` is the repaired R2 adapter recorded in the stored final-test release metadata, not the earlier preflight adapter.
- Each October auxiliary stage requires `llm_training_grid_manifest.json`, its anchor, prepared views/features, exact model files, and the code hashes enumerated in that manifest. Both stored stages explicitly require Protocol A. M3 Protocol B executed source was not found locally; manuscript means do not supply that missing runner or its execution evidence.
- Mechanism execution requires its package/grid/runtime bindings and data views. `checkpoint_storage.py` enforces a stage-local output root. The completed no-preference study reused authenticated prior `no_preference` trajectories; the historical worker intentionally does not retrain them. `source_ablation_engine.py` preserves that prior source. Its other historical variants are not the four mechanism ablations reported above.
- LLM generation requires caller-supplied bound plans and `DEEPSEEK_API_KEY` in the process environment. No credential is included. The original provider alias, request settings, prompt bytes, JSON schemas, response acceptance, and transport/cache semantics are retained. The concurrency code requires the recorded runtime contracts; no assumption is made that a historical provider alias still resolves to the same immutable model.
- `llm/fewshot/build_llm_plan.py` contains the exact historical deterministic example-selection rule. It is a source reference with local acquisition paths and reads known-label training views when executed; it must not be imported as a library. It selects two examples per class by the recorded SHA-256 ranking and orders them genuine, fake, genuine, fake. Redistributable training views and new path bindings are prerequisites.
- The historical USB evaluation module retains unused dispatch branches for the broader original study; only its `pseudolabel` method is in this release scope. Its SetFit engine is not included. The inherited files named `setfit_access_audit.py` are filesystem guard dependencies of the executed auxiliary workers. They do not add SetFit as a formal method; no SetFit engine or result is included here.

## Executed environment

The stored October runtime records specify Python 3.12 and:

```text
torch==2.8.0+cu128
transformers==4.46.3
tokenizers==0.20.3
numpy==2.3.2
pandas==2.2.3
scipy==1.15.3
scikit-learn==1.6.1
```

The backbone is `FacebookAI/roberta-base` revision `e2da8e2f811d1448a5b465c236feacd80ffbac7b`. The repository's historical Windows CPU lock is a separate engineering environment, not this executed CUDA environment. No new CPU/GPU equivalence or empirical reproduction claim follows from syntax, hash, or AST checks.
