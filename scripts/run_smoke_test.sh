#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASETS=("amazon_cg_or" "bfrd_bengali")
mkdir -p logs/smoke_test outputs/smoke_test results figures/smoke_test experiments/splits_smoke_test

"${PYTHON_BIN}" scripts/resume_status.py --command_note "scripts/run_smoke_test.sh preflight" > logs/smoke_test/preflight.log 2>&1

for DATASET in "${DATASETS[@]}"; do
  "${PYTHON_BIN}" train.py \
    --data_dir "data/processed/${DATASET}" \
    --dataset_name "${DATASET}" \
    --output_dir "outputs/smoke_test/${DATASET}/llm_pdpl" \
    --encoder_type simple \
    --epochs 1 \
    --steps_per_epoch 2 \
    --batch_size 8 \
    --eval_batch_size 16 \
    --known_fake_ratio 0.20 \
    --seed 42 \
    --max_train_samples 500 \
    --max_valid_samples 200 \
    --max_test_samples 200 \
    --split_dir experiments/splits_smoke_test \
    --result_file results/smoke_test_results.csv \
    --limited_curve_file results/smoke_test_limited_label_curve.csv \
    > "logs/smoke_test/${DATASET}_llm_pdpl.log" 2>&1

  "${PYTHON_BIN}" evaluate.py \
    --checkpoint "outputs/smoke_test/${DATASET}/llm_pdpl/best.pt" \
    --data_file "data/processed/${DATASET}/test.csv" \
    --output_json "outputs/smoke_test/${DATASET}/llm_pdpl/eval_metrics.json" \
    --predictions_csv "outputs/smoke_test/${DATASET}/llm_pdpl/eval_predictions.csv" \
    > "logs/smoke_test/${DATASET}_evaluate.log" 2>&1

  "${PYTHON_BIN}" run_baselines.py \
    --data_dir "data/processed/${DATASET}" \
    --dataset_name "${DATASET}" \
    --output_dir outputs/smoke_test/baselines \
    --baselines tfidf_lr \
    --known_fake_ratio 0.20 \
    --seed 42 \
    --max_train_samples 500 \
    --max_test_samples 200 \
    --split_dir experiments/splits_smoke_test \
    --result_file results/smoke_test_results.csv \
    > "logs/smoke_test/${DATASET}_baseline.log" 2>&1
done

"${PYTHON_BIN}" scripts/plot_results.py \
  --main_results results/smoke_test_results.csv \
  --baseline_results results/smoke_test_results.csv \
  --limited_label_curve results/smoke_test_results.csv \
  --ablation_results results/ablation_results.csv \
  --prediction_glob "outputs/smoke_test/**/*predictions.csv" \
  --figures_dir figures/smoke_test \
  > logs/smoke_test/plot_results.log 2>&1
printf "Smoke test finished. Logs are in logs/smoke_test/ and outputs are in outputs/smoke_test/.\n"
