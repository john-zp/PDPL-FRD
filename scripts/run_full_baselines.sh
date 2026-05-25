#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASETS=("amazon_cg_or" "bfrd_bengali" "vispamreviews" "ott_op_spam_corpus" "difraud_product_reviews")
RATIOS=("0.05" "0.10" "0.20" "0.40" "1.00")
SEEDS=("42" "2024" "2025")
BASELINES=("tfidf_lr" "tfidf_svm" "tfidf_rf" "tfidf_xgb" "tfidf_lgbm" "textcnn" "bilstm" "limited_supervised" "pseudo_labeling" "self_training" "bert" "roberta" "deberta")
mkdir -p logs outputs/baselines results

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
      "${PYTHON_BIN}" run_baselines.py \
        --data_dir "data/processed/${DATASET}" \
        --dataset_name "${DATASET}" \
        --output_dir outputs/baselines \
        --baselines "${BASELINES[@]}" \
        --known_fake_ratio "${RATIO}" \
        --seed "${SEED}" \
        --epochs 3 \
        --batch_size 32 \
        --skip_existing \
        --result_file results/baseline_results.csv \
        > "logs/baselines_${DATASET}_ratio_${RATIO}_seed_${SEED}.log" 2>&1
    done
  done
done
