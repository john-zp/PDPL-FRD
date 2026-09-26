# Reproducibility scope and commands

The release distinguishes three objects:

1. The preserved scientific computation and frozen protocol configuration.
2. CPU synthetic unit tests of contracts and portable file interfaces.
3. The completed research result CSVs and first-pass provider cache identity.

CPU synthetic PASS is not new performance evidence or a promise of bitwise
GPU reproduction. Original research used RoBERTa under the versions recorded
in `manifests/model_tokenizer_identity.json`; release tests use a CPU-only wheel.
Public path adapters are disclosed separately from unchanged scientific
functions in the source-provenance manifests. Original archived run hashes are
not falsely asserted to match newly serialized public reproduction directories.

## Install for CPU release checks

Use Python 3.12 in a fresh virtual environment. Install the CPU PyTorch wheel
first, then the remaining dependencies:

Run all commands from the repository checkout root. Prompts, configurations,
manifests and result CSVs are checkout resources, not installed wheel data.

```bash
python -m venv .venv
# Activate the environment for your operating system.
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install --no-deps --no-build-isolation .
python -m pytest -q
python scripts/reproduce_paper_tables.py --output build/tables
python scripts/reproduce_paper_figures.py --output build/figures
python scripts/scan_public_release.py --output build/secret_scan.json
```

The accompanying environment lock/record identifies the tested CPU environment.
It is not a claim that the original GPU runtime was CPU-only. Tests and
reproduction scripts do not fetch weights, call hosted providers or load private
research prediction arrays. Fonts may fall back from Times New Roman to DejaVu
Serif; coordinates, values and source bindings remain verifiable, but PDF binary
hash equality across OS/font/Matplotlib versions is not promised.

## Public full-training entry points (not run in release preparation)

```bash
python scripts/train_protocol_a.py --inputs data/inputs/A/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method a3 --replicate replicate_1 --output outputs/A/amazon42/a3/replicate_1
python scripts/train_protocol_a.py --inputs data/inputs/A/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method a1 --replicate replicate_1 --output outputs/A/amazon42/a1/replicate_1
python scripts/train_protocol_b.py --inputs data/inputs/B/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method b2 --replicate replicate_1 --output outputs/B/amazon42/b2/replicate_1
python scripts/train_protocol_b.py --inputs data/inputs/B/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method b1 --replicate replicate_1 --output outputs/B/amazon42/b1/replicate_1
python scripts/train_protocol_b.py --inputs data/inputs/B/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method revised_v1 --replicate replicate_1 --output outputs/B/amazon42/revised_v1/replicate_1
python scripts/train_auxiliary.py --prepared data/inputs/A/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method M2 --replicate replicate_1 --output outputs/A/amazon42/M2/replicate_1
python scripts/train_auxiliary.py --prepared data/inputs/A/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method M3 --replicate replicate_1 --cue-cache-root local_artifacts/original_flash_cache --output outputs/A/amazon42/M3/replicate_1
```

Full RoBERTa training may require GPU resources. These commands are documentation
for external reproduction, not actions performed to prepare this release. Each
output is exclusive; no overwrite/resume heuristic changes experiment identity.
The five-round budget and all method parameters come from the frozen configs.

Run replicate_2 independently when reproducing determinism. The public gate
adapter `pdpl_frd.controls.reproducibility.compare_pair` compares duplicate-run state/trajectory and
validation values. A2 additionally requires the completed A3 gate and **matching**
replicate trajectory:

```bash
python scripts/compare_replicates.py outputs/A/amazon42/a3
python scripts/train_protocol_a.py --inputs data/inputs/A/amazon42/prepared.json --snapshot local_models/e2da8e2f811d1448a5b465c236feacd80ffbac7b --method a2 --replicate replicate_1 --replay-source outputs/A/amazon42/a3/replicate_1 --replay-gate outputs/A/amazon42/a3/reproducibility_report.json --output outputs/A/amazon42/a2/replicate_1
```

No different-seed or cross-replicate trajectory selection is permitted. See the
gate's documented function schema before invoking A2; missing or inconsistent
hash bindings stop the adapter.

## Frozen evaluation and tables

See `EVALUATION.md` for exact checkpoint-content/file/projector/threshold/input
bindings and the explicit one-shot export/evaluation commands. Thresholds are
already bound from validation; no final-input threshold tuning or checkpoint
reselection occurs. M4 is a shared predictor per dataset, never three seed runs.

`reproduce_paper_tables.py` copies existing full-precision cells for Tables 2–6
and Appendix B. Means, SDs and paired deltas are never recalculated. Figure
scripts consume the same hashes and record each coordinate's source row/column.
Round diagnostics remain post-run training-pool analysis, not independent test
replicates. The selection of replicate_1 is prescribed; replicate_2 is excluded.

## Hosted provider limitation

DeepSeek Flash is a rolling API identity without a cryptographically pinned
snapshot guarantee. The reproducibility object is the immutable first-pass
response cache. Exact role prompts/schema/effective config are supplied; this
release has no network generation dispatcher, retry queue or embedded credential.
Generating again would be new evidence and must not replace the original cache.

Historical Legacy test results had been seen before the current method freeze.
The final evaluation is consequently not described as completely unseen external
confirmation. Negative/heterogeneous comparisons are retained, and no post-test
method development is represented by the public release.
