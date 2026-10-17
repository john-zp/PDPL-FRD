# PDPL-FRD

Code and data resources for **A progressive disentangled preference learning framework for limited-label fake review moderation**.

**[Research supporting tables and figures (PDF)](docs/PDPL_supporting_material.pdf)** — extended component ablations, both decision thresholds, candidate-mining diagnostics, and a separately identified Historical Legacy PDPL label-ratio study.

## Current methods

| Method | Role |
|---|---|
| PDPL (M1) | Text-only progressive disentangled preference learning |
| M2 | PDPL with eight deterministic statistical features |
| M3 | PDPL with six Flash-derived numerical cues |
| M4 | Direct zero-shot Flash predictor; no training-seed SD |
| Few-shot | Four observed examples: two genuine and two fake; variability across three fixed example sets |
| PDPL-WGM | PDPL with Warm-up and Gated Mining, under Protocol B; source identifiers remain `revised_v1` |
| Supervised CE / CE-replay | Observed-label supervision and the exposure-matched replay control |
| USB PseudoLabel | RoBERTa-based semi-supervised comparator |

The four component interventions remove mining, disentanglement, preference loss, or reward calibration. They are the executed, interdependent configurations, not four independently isolated causal effects. The code index identifies their exact implementations.

**Protocol A** observes all genuine training labels and 20% of fake labels. **Protocol B** observes 20% of each class, leaving a mixed unlabeled pool. Training seeds are 42, 2024, and 2025. A second execution checks reproducibility; it is not another statistical seed. Checkpoint and decision-threshold selection use validation data. The fixed threshold is 0.5.

## Code and data

```text
pdpl_frd/   preserved canonical scientific functions and public core interfaces
canonical/  executed extension sources, configurations and prompts
configs/    original frozen core configurations
scripts/    public data, core training and evaluation entry points
data/       licensed datasets, exact splits and acquisition instructions
docs/       supporting PDF and reproduction documentation
```

Start with the [executed-code index](canonical/README.md) and [dataset instructions](data/README.md). They distinguish preserved execution snapshots from portable interfaces and state the inputs each entry point needs. Scientific functions, source identifiers, masks and seeds are preserved.

The datasets are Amazon CG/OR, BFRD Bengali, Ott, and DIFrauD-Product. Their labels have different collection and construction histories. Each dataset retains its own license and attribution. Where redistribution is restricted, source links, split identities and reconstruction code are supplied instead of review text.

Install dependencies appropriate to the documented execution environment. Public core entry points include `scripts/prepare_masks.py`, `scripts/train_protocol_a.py`, `scripts/train_protocol_b.py`, and `scripts/evaluate.py`; the extension index covers auxiliary training, direct prediction, USB and component ablations. Training and hosted API generation are explicit user actions, never part of installation.

The executed hosted model identifier is `deepseek-flash` at the DeepSeek Responses endpoint. It is a dynamic alias, not an immutable weight version. Prompts, schemas, generation parameters and parsing rules are retained. Supply credentials through your own environment; no API key is included. Fresh hosted responses are not guaranteed to reproduce historical responses.

## Results and historical code

Results are presented in the [supporting PDF](docs/PDPL_supporting_material.pdf). This checkout does not distribute checkpoints, training logs, per-seed result CSVs, predictions or response caches. Historical files remain in Git history; their presence there does not make them current results.

The initial implementation is preserved at commit [`5a7b02c`](https://github.com/john-zp/PDPL-FRD/tree/5a7b02cc3ea97067caf8a7de0a4078b0ab010a7b). Its Historical Legacy PDPL results must not be relabeled as current M1, M3 or PDPL-WGM results. Cite the manuscript and the exact code commit used.
