# Frozen evaluation interface

The public scientific metric functions are copied from the Canonical evaluation
source. Model/method tests use artificial arrays/text; table/figure checks compare
existing released CSV values. No paper prediction was rerun and no reported
metric was recalculated during release preparation.

## Selection and metrics

The checkpoint rule is maximum validation Macro-F1 at 0.5, with earliest epoch
breaking ties. Restore its model and matching projector before evaluation.
Validation-selected threshold is a mandatory secondary operating point using
the same checkpoint. Candidate thresholds are the unique sorted union of
validation probabilities, 0, 0.5, and `nextafter(max_probability, +inf)`.
Macro-F1 comparisons use exact rational confusion-count expressions. Ties select
the threshold nearest 0.5, then the smaller threshold. Predictions use `>=`.

Trained logits are converted by float64 `exp(-logaddexp(0,-logit))`; M4 already
contains probabilities and receives no sigmoid transformation. Final evaluation
reads the threshold's exact hexadecimal float from its prior validation binding.
It never tunes on final labels or scores, calibrates scores, retrains or reselects
a checkpoint.

Macro-F1, Fake-F1, RRPR (`TN/(TN+FP)`) and confusion matrices are reported at both
operating points. AP is `sklearn.average_precision_score` and is reported only
once per score vector. Historical fields named PR-AUC implemented AP where that
mapping was verified; trapezoidal PR-AUC is not substituted.

## Prepare label-free inputs without a model forward

```bash
python scripts/evaluate.py prepare --view local_artifacts/text_view.json --view-sha256 <SHA256> --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method paper_spec_pdpl --output local_artifacts/evaluation_inputs
```

The input has exactly `sample_ids` and `texts`, two aligned lists with exact
original strings; no labels or other metadata are accepted. Obtain these strings
through the repository's documented data preparation, preserving row order and
the registered reader semantics. The tokenizer is verified against the complete
model identity and uses max length 256, truncation and max-length padding exactly
as training. The output directory is new; it contains `tokens.npz`, IDs and an
input identity receipt. No model is instantiated.

For M2, set `--method M2`; the command adds the unchanged statistical features.
For M3, supply `--method M3 --auxiliary <numeric_artifact.json>
--auxiliary-sha256 <SHA256>`. This is an externally obtained, hash-bound export
from the original first-pass cache, not a new provider response. It has exactly
`sample_ids`, `cue_order` (the six registered names), `cues` (n by 6 numeric
lists), and `cue_valid` (integer zero/one). IDs/order must match; invalid rows
must have the registered six 0.5 placeholders. Redistribution of this numeric
artifact is withheld pending permission; the public code does not manufacture
or regenerate it. M4 needs no tokenizer or model forward.

## One-shot checkpoint export

```bash
python scripts/evaluate.py checkpoint --binding local_artifacts/checkpoint_binding.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --output exports/binding01
```

`checkpoint_binding.json` contains exactly:

```json
{
  "method": "paper_spec_pdpl", "seed": 42, "replicate": "replicate_1",
  "checkpoint": {"path": "best.pt", "sha256": "<file SHA256>"},
  "checkpoint_content_sha256": "<state_sha256(checkpoint)>",
  "model_state_sha256": "<state_sha256(checkpoint[model])>",
  "projector_present": true,
  "projector_content_sha256": "<state_sha256(checkpoint[projector])>",
  "best_global_step": 200, "best_phase": "<recorded phase>",
  "validation_selected_threshold_hex": "<exact validation threshold .hex()>",
  "selection_split": "validation",
  "tokenized_inputs": {"path": "tokens.npz", "sha256": "<SHA256>"},
  "sample_ids": {"path": "sample_ids.json", "sha256": "<SHA256>"},
  "auxiliary_inputs": null,
  "snapshot_files": [{"path": "config.json", "sha256": "<SHA256>"}]
}
```

The sample fields above are a schema example, not a paper checkpoint binding;
copy actual identities from the archived run. The public model/tokenizer identity manifest additionally verifies the complete
local snapshot; its directory basename must equal revision
`e2da8e2f811d1448a5b465c236feacd80ffbac7b`. Include all model/tokenizer files
in `snapshot_files`. Bound artifact paths are relative to their binding directory
(snapshot entries are relative to snapshot). Inputs are label-free numpy files:
`input_ids` and `attention_mask`, both int64 `(n,256)`, and ordered unique IDs.
M2 `auxiliary_inputs` binds an NPZ with `stat_features`; M3 binds an NPZ with
`llm_cues` and `llm_valid`. CE and a Revised-v1 warm-up checkpoint have no
projector; joint PDPL checkpoints use their matching saved projector.

The output directory must not exist. An exclusive intent is written before model
loading; an interrupted attempt is not automatically retried. The exported
files contain IDs, raw logits, probabilities, and both predictions, followed by
content hashes and a completion record. No labels are read or metrics computed,
and no optimizer is instantiated or stepped. Archived optimizer state may be
deserialized when loading the checkpoint. This public adapter retains the original final
classification paths but replaces environment-specific dispatch and artifact
locations with explicit inputs. Archived paper runtime was torch 2.8.0+cu128,
transformers 4.46.3 and numpy 2.3.2; different devices/libraries are not a promise
of bitwise parity with the reported GPU run.

## Evaluate already-exported continuous scores

```bash
python scripts/evaluate.py scores --binding local_artifacts/score_binding.json --output reports/final.json
```

The binding must contain `scores` and `labels` objects (relative `path` plus
SHA256 of one-dimensional numpy arrays), `validation_selected_threshold_hex`,
and `selection_split="validation"`. For M4 also include `method="M4"`, the
dataset identity and `seed=null`. A seeded M4 record is rejected. No inference
is performed by this command and no operating point is selected from these
inputs. The output is exclusive and contains a single AP value and two
threshold-dependent views.

Paper tables are reproduced from released final CSV strings using the dedicated
table script, not by running these evaluation commands on paper arrays.
