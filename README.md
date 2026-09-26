# PDPL-FRD: DSS revision code release candidate

**A progressive disentangled preference learning framework for limited-label fake review moderation**

This release implements the manuscript's **Canonical Original Paper-Spec PDPL**,
its supervised and exposure-replay controls, the separately identified Revised
v1 robustness variant, and the M1/M2/M3/M4 auxiliary-evidence study. It replaces
the old generic implementation as the current entry point without rewriting
Git history. The old repository HEAD is preserved by `legacy-submission-2026`.

This is a local release candidate until the publication verification record says
that the GitHub tag was pushed and freshly cloned. The intended tag is
`v2.0.0-dss-revision`; a reserved name is not a claim that the remote release exists.

## Method identities

| Identity | Setting and role |
|---|---|
| Canonical PDPL / A3 / M1 | Paper-Spec floor quota, previous-Q reference/projector, full SVD, observed-only CE, instantaneous RC |
| Protocol A | All genuine plus 20% fake observed; A1 natural balanced CE, A2 matching-trajectory CE control, A3 text-only PDPL |
| Protocol B | 20% genuine plus 20% fake observed; mixed U; B1 known-only CE and Original B2 PDPL |
| Revised v1 | Separate B variant: 200-step CE warm-up, then genuine-tail eligibility gate and maximum capacity |
| M2 | Protocol A PDPL with exact eight-dimensional statistical classification side head |
| M3 | Protocol A PDPL with six genuine DeepSeek Flash cues and the same side-head family |
| M4 | Direct zero-shot Flash, one shared predictor per dataset, no seed SD |

M2/M3 jointly train the core and auxiliary head; “fixed method specification” does
not mean frozen core parameters. Cues do not enter representation concatenation,
cosine ranking, projector construction or preference/RC directly. Historical
“LLM-PDPL” naming does not establish genuine LLM evidence. See
[method identities](docs/METHOD_IDENTITIES.md) and
[Legacy differences](docs/LEGACY_DIFFERENCES.md).

## Repository structure

```text
pdpl_frd/         preserved scientific modules plus canonical/, controls/,
                  revised_v1/, auxiliary/, evaluation/ public interfaces
configs/          Protocol A/B, Revised v1, auxiliary configurations
prompts/          exact M3/M4 prompts and strict schemas
scripts/          data/mask preparation, training, evaluation, table/figure tools
manifests/        source/model/split/mask/result identities and checksums
results/final/    unchanged final-result and post-run diagnostic CSVs
tests/            CPU unit and synthetic contract tests
docs/             reproduction, data boundaries, method identities and crosswalk
```

Package-root `pdpl_frd/canonical_*.py` compatibility names preserve imports and reduce the
diff from sealed scientific functions. They are part of the current method,
not a fallback to the historical Legacy training interface.

## Installation and CPU smoke checks

Use Python 3.12 and a virtual environment:

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation .
python -m pytest -q
```

Model/method tests use invented arrays/text: floor quota, previous-Q timing, full SVD,
CE masks, Revised gate, M2 exact features, M3 schema/order, side-head behavior
and validation-only threshold rules. They are not performance evidence. This
release preparation does not run GPU training, paper inference or hosted APIs.

## Data preparation

Acquire the original data under its source terms. Review text, private sample
artifacts, checkpoints and model weights are not redistributed. Exact acquisition
and checksum limitations are documented in [DATA_PREPARATION.md](docs/DATA_PREPARATION.md).

```bash
python scripts/prepare_data.py --source local_data/original_processed --output data/revision_clean
python scripts/prepare_masks.py --data data/revision_clean --output data/inputs/A/amazon42 --dataset amazon_cg_or --seed 42 --protocol A
```

Expected split and mask hashes are published. Mask memberships are reconstructed
locally, not redistributed as raw row-level research data. Input mismatches stop
preparation; they are not silently normalized into a different experiment.

## Full training and frozen evaluation

Full RoBERTa training may require a GPU. The concrete commands for A1/A2/A3,
B1/B2/Revised v1 and M2/M3 are in [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
They were **not** run during release preparation. For example:

```bash
python scripts/train_protocol_a.py --inputs data/inputs/A/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method a3 --replicate replicate_1 --output outputs/A/amazon42/a3/replicate_1
```

[EVALUATION.md](docs/EVALUATION.md) specifies frozen checkpoint/projector,
validation-threshold and input bindings. Explicit evaluation entry points are:

```bash
python scripts/evaluate.py checkpoint --binding local_artifacts/checkpoint_binding.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --output exports/binding01
python scripts/evaluate.py scores --binding local_artifacts/score_binding.json --output reports/final.json
```

They refuse output overwrite and do not reselect a checkpoint or threshold from
final inputs. Use table reproduction below to inspect the paper values without
running models or recalculating metrics.

## Reproduce paper tables and figures

```bash
python scripts/reproduce_paper_tables.py --output build/tables
python scripts/reproduce_paper_figures.py --output build/figures
```

The scripts verify source hashes and reformat existing cells: no metric, mean,
SD or paired-delta recomputation. Table outputs retain full source precision;
Figures 3–7 retain the manuscript's data coordinates and source bindings.
M4 SD stays absent. All prescribed seeds and unfavorable outcomes are retained.
See [PAPER_CODE_CROSSWALK.md](docs/PAPER_CODE_CROSSWALK.md).

## LLM auxiliary evidence

The formal generator is DeepSeek `deepseek-flash`, Responses API, original
language, temperature 0, reasoning effort none, no seed, no tools/history or
retrieval. Exact prompts/schema/config and first-pass failure semantics are in
`prompts/`, `configs/auxiliary/` and
[AUXILIARY_EVIDENCE.md](docs/AUXILIARY_EVIDENCE.md).

No raw provider payload/cache is redistributed, and no API client or credential
is embedded. Original sealed cache access is required for exact M3/M4 evidence
reproduction. A failed cue uses six 0.5 placeholders plus validity 0; these are
not provider outputs. M4 missing output uses its declared 0.5 placeholder and
missingness flags. First-pass cache identity, not a reproducible cloud seed,
defines the evidence; immutable provider snapshot guarantees are unavailable.

## Historical Legacy and citation

Old HEAD `5a7b02cc3ea97067caf8a7de0a4078b0ab010a7b` is preserved by
`legacy-submission-2026`; it used different candidate rounding/projection/CE
semantics and must not be relabeled Canonical. No old history or adverse result
is silently deleted by this working-tree reorganization.

Use `CITATION.cff` and cite the accompanying manuscript plus the exact release
tag and 40-character commit actually used. No accepted-publication DOI or final
authorship metadata is invented in this candidate.

## Scope and limitations

The controlled study covers only Amazon CG/OR and BFRD Bengali with seeds
42/2024/2025. Classification, ranking and candidate reliability are distinct
outcomes. Revised v1 does not establish stable classification improvement;
LLM gains are heterogeneous. Historical test exposure limits external-confirmation
claims. Synthetic testing does not establish GPU bitwise equivalence. Original
data and first-pass cache redistribution rights remain unestablished, so access
limitations are explicit rather than hidden behind incomplete download scripts.
