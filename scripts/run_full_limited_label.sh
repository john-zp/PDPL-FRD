#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASETS=("amazon_cg_or" "bfrd_bengali" "vispamreviews" "ott_op_spam_corpus" "difraud_product_reviews")
RATIOS=("0.05" "0.10" "0.20" "0.40" "1.00")
SEEDS=("42" "2024" "2025")
mkdir -p logs outputs/limited_label results

NEED_PREPARE=0
for DATASET in "${DATASETS[@]}"; do
  for SPLIT in train valid test; do
    if [ ! -f "data/processed/${DATASET}/${SPLIT}.csv" ]; then
      NEED_PREPARE=1
    fi
  done
done
if [ "${NEED_PREPARE}" -eq 1 ]; then
  "${PYTHON_BIN}" scripts/prepare_datasets.py
else
  echo "Processed datasets already present; skipping dataset preparation"
fi

for DATASET in "${DATASETS[@]}"; do
  if [ ! -f "data/processed/${DATASET}/train.csv" ]; then
    echo "Skipping ${DATASET}: data/processed/${DATASET}/train.csv is missing"
    continue
  fi
  for RATIO in "${RATIOS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      OUT="outputs/limited_label/${DATASET}/ratio_${RATIO}_seed_${SEED}"
      if [ -f "${OUT}/test_metrics.json" ]; then
        echo "Skipping completed limited-label run: ${OUT}"
        continue
      fi
      "${PYTHON_BIN}" train.py \
        --data_dir "data/processed/${DATASET}" \
        --dataset_name "${DATASET}" \
        --method_name "LLM-PDPL" \
        --variant "full" \
        --output_dir "${OUT}" \
        --encoder_type transformer \
        --model_name roberta-base \
        --epochs 5 \
        --steps_per_epoch 200 \
        --batch_size 16 \
        --eval_batch_size 32 \
        --known_fake_ratio "${RATIO}" \
        --seed "${SEED}" \
        --no_save_checkpoint \
        --result_file results/main_results.csv \
        --limited_curve_file results/limited_label_curve.csv \
        > "logs/limited_label_${DATASET}_ratio_${RATIO}_seed_${SEED}.log" 2>&1
    done
  done
done
