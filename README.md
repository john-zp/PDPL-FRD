# PDPL-FRD: Progressive Disentangled Preference Learning for Fake Review Detection under Limited Labels

This repository is a task-specific refactor inspired by the two uploaded codebases:

- `DisentangledPreferenceOptimization`: reward calibration / disentanglement-band style preference optimization.
- `Disco`: disentangled credible-content modeling, null-space projection, and progressive mining under limited credibility labels.

The code here changes the task from LLM alignment / credible recommendation to **fake review detection**.

## Core idea

A fake review often contains useful product semantics as well as deceptive/fabricated signals. Instead of learning a single mixed representation, PDPL-FRD learns:

- a **semantic representation** that preserves product/review meaning;
- a **fake-aware representation** that captures deceptive signals;
- a **fake-feature null-space projection** that suppresses fake-related directions;
- a **progressive fake miner** that expands the fake-feature set when only a small fraction of fake reviews are labeled;
- a **preference loss with reward calibration** where real reviews are treated as winners and fake/pseudo-fake reviews as losers.

## Expected data format

Prepare CSV or JSONL files with at least:

```text
review_text,label
```

where `label=0` means real/genuine and `label=1` means fake/deceptive.

Optional columns are supported and used for better pair construction when present:

```text
user_id,product_id,rating,timestamp
```

Recommended layout:

```text
data/my_reviews/
├── train.csv
├── valid.csv
└── test.csv
```

## Quick start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Train with a lightweight simple encoder

```bash
python train.py \
  --data_dir data/my_reviews \
  --output_dir outputs/pdpl_simple \
  --encoder_type simple \
  --epochs 10 \
  --batch_size 32 \
  --known_fake_ratio 0.2 \
  --gamma 0.3 \
  --use_projection \
  --use_reward_calibration
```

### 3. Train with a Transformer encoder

```bash
python train.py \
  --data_dir data/my_reviews \
  --output_dir outputs/pdpl_roberta \
  --encoder_type transformer \
  --model_name roberta-base \
  --epochs 5 \
  --batch_size 16 \
  --known_fake_ratio 0.2 \
  --gamma 0.3 \
  --use_projection \
  --use_reward_calibration
```

### 4. Evaluate

```bash
python evaluate.py \
  --checkpoint outputs/pdpl_simple/best.pt \
  --data_file data/my_reviews/test.csv
```

## Important arguments

| Argument | Meaning |
|---|---|
| `--known_fake_ratio` | Fraction of fake labels kept in training; remaining fake reviews are treated as unlabeled to simulate limited labels. |
| `--gamma` | Maximum proportion of unlabeled samples progressively mined as pseudo fake. |
| `--projector_threshold` | Singular-value threshold for fake-feature null-space projection. |
| `--use_projection` | Enable fake-feature null-space projection. |
| `--use_reward_calibration` | Enable DB/RC-style backward-only reward calibration for pairwise preference learning. |
| `--lambda_ce` | Weight of supervised CE loss on known labels. |
| `--lambda_pref` | Weight of real-vs-fake preference loss. |
| `--lambda_dis` | Weight of disentanglement regularization. |

## Outputs

Each run writes:

```text
output_dir/
├── best.pt
├── args.json
├── metrics.json
└── training_log.jsonl
```

`training_log.jsonl` includes loss terms, pseudo-fake counts, reward calibration alpha, and validation metrics.

## Notes

This is a clean research implementation. It intentionally avoids directly reusing the original diffusion recommender training loop because fake review detection is a discriminative text classification / ranking problem, not a sequential content-generation recommendation problem.
