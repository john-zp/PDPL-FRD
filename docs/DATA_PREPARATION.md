# Data acquisition, preparation and distribution boundary

## Acquire data from its owners

This repository does **not** redistribute Amazon/BFRD review text, author or
product metadata, sample-level labels, sample IDs, derived row memberships,
provider raw responses, checkpoints or pretrained weights. The retained study
files did not establish a redistribution license covering all of those items.
No permission is inferred from public download availability. Obtain the data
from the original source under its applicable terms:

- Amazon CG/OR: Amin Farhan (2024), *Fake Online Reviews Detection Using Advanced
  Machine Learning*, Zenodo, as identified by the existing manuscript reference.
- BFRD: G. M. Shahariar et al. (2024), *Bengali Fake Reviews: A Benchmark Dataset
  and Detection System*, Neurocomputing 592, 127732.

The archived bibliography did not provide a pinned downloadable source URL or a
complete raw-to-original-split acquisition script for these two converted
packages. This release does not invent either. For an exact paper reproduction,
obtain the authors' original processed split package and verify the **source**
checksums in `manifests/data_preparation_identity.json`. A newly downloaded or
newly split corpus is not automatically the same evaluation. The preprocessing
implementation below starts at these original processed splits. The limitation
is explicit; arbitrary upstream row ordering must not be claimed identical.

## Required local layout

```text
local_data/original_processed/
  amazon_cg_or/{train,valid,test}.csv
  bfrd_bengali/{train,valid,test}.csv
```

Each CSV needs `review_text` and binary `label` (`0=genuine`, `1=fake`). Preserve
original columns and row order for the published file hashes: the Amazon
processed splits include product/category and rating grouping fields; BFRD has
its original provenance fields. Converting labels or rebuilding the split is a
separate upstream operation and is not silently performed by the released
Canonical loader. Source-language text is retained; no translation is used.

## Exact retained-data procedure

```bash
python scripts/prepare_data.py --source local_data/original_processed --output data/revision_clean
```

This command copies the existing `mixed_dedup_v1` function. It normalizes only
the duplicate-detection key using Unicode NFKC, casefolding and collapsed
whitespace, retaining punctuation. It removes empty keys and all members of
conflicting-label groups; other duplicate groups retain test first, then
validation, then training, with original source row as tie-break. Original
review strings, retained split membership and row order stay unchanged. Sample
IDs use the original dataset/split/source-row and first 20 hexadecimal characters
of the original text SHA256. It refuses to overwrite prior outputs.

This historical preprocessing stage considers the existing splits jointly; it
is not a new random split or a training-time use of test labels. The preparation
was completed before the frozen method evaluation. Release tests exercise this
function on invented fixtures only and do not reopen research test inputs.

Compare generated retained-file checksums with `manifests/data_manifest.json`.
The preparation manifest records the expected source and output hashes/counts.
Do not bypass a mismatch or substitute historical totals. Counts are:

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| Amazon CG/OR | 32318 | 4043 | 4044 |
| BFRD Bengali | 7225 | 902 | 906 |

## Protocol A/B masks and observed-only views

```bash
python scripts/prepare_masks.py --data data/revision_clean --output data/inputs/A/amazon42 --dataset amazon_cg_or --seed 42 --protocol A
python scripts/prepare_masks.py --data data/revision_clean --output data/inputs/B/amazon42 --dataset amazon_cg_or --seed 42 --protocol B
```

Repeat only for the specified datasets and seeds 42/2024/2025. The command uses
the unchanged `canonical_data.prepare_canonical_data`. Protocol A observes all
genuine labels and 20% of fake labels. B observes 20% of each class. Fake masks
use a dedicated NumPy `RandomState(seed)` class-row shuffle, Python `round`, and
sorted selected rows; B uses an independent equal-seed genuine shuffle. This
mask rounding is distinct from the **floor** rule for mining quota.

`manifests/split_and_mask_identity.json` provides all 12 original mask identities
and source bindings, not sample-level membership files. Local preparation
recreates memberships and their exact content hashes. Compare those identities;
the registry documents how the mask content hash and file serialization differ.

Preparation reads only train/validation here. It emits:

- `known_train.json`: sorted R union K only;
- `progressive_train.json`: original training order, all U observed targets -1;
- `validation.json`: labeled validation view;
- `mask.json` and `prepared.json`: identities, observed R/K/U memberships and
  SHA-bound relative view paths. Hidden-U class truth is not exported.

CE loads only the known view. Revised v1 lazily opens the progressive view after
step 200. Product/rating grouping keys follow the original rule; missing grouping
values are rejected instead of repaired using a new convention. These locally
generated files contain research data and are ignored by Git.

## Model and auxiliary inputs

Acquire the RoBERTa snapshot `FacebookAI/roberta-base` at revision
`e2da8e2f811d1448a5b465c236feacd80ffbac7b` through its official distribution.
Keep it in a local directory whose basename is that revision. The complete
model/tokenizer file identities are in `manifests/model_tokenizer_identity.json`;
training/export verify the local snapshot and do not auto-upgrade or silently
download another revision.

M2 computes its eight exact deterministic features locally. M3 reproduction
requires the **original first-pass Flash cache** and its matching sample/text
identities; it is not redistributed here because redistribution/privacy
permission was not established. No alternative numerical cues are fabricated.
See `AUXILIARY_EVIDENCE.md` for the original cache layout, exact prompts, schema
and placeholder semantics. Access to the original research artifacts is an
additional requirement for reproducing M3/M4 predictions, whereas the released
final tables/figures reproduce directly from the included aggregate/result CSVs.

