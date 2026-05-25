@echo off
setlocal enabledelayedexpansion
if "%PYTHON_BIN%"=="" set PYTHON_BIN=python
if not exist logs mkdir logs
if not exist logs\smoke_test mkdir logs\smoke_test
if not exist outputs mkdir outputs
if not exist outputs\smoke_test mkdir outputs\smoke_test
if not exist results mkdir results
if not exist figures mkdir figures
if not exist figures\smoke_test mkdir figures\smoke_test
if not exist experiments\splits_smoke_test mkdir experiments\splits_smoke_test

%PYTHON_BIN% scripts\resume_status.py --command_note "scripts\run_smoke_test.bat preflight" > logs\smoke_test\preflight.log 2>&1

for %%D in (amazon_cg_or bfrd_bengali) do (
  %PYTHON_BIN% train.py ^
    --data_dir data\processed\%%D ^
    --dataset_name %%D ^
    --output_dir outputs\smoke_test\%%D\llm_pdpl ^
    --encoder_type simple ^
    --epochs 1 ^
    --steps_per_epoch 2 ^
    --batch_size 8 ^
    --eval_batch_size 16 ^
    --known_fake_ratio 0.20 ^
    --seed 42 ^
    --max_train_samples 500 ^
    --max_valid_samples 200 ^
    --max_test_samples 200 ^
    --split_dir experiments\splits_smoke_test ^
    --result_file results\smoke_test_results.csv ^
    --limited_curve_file results\smoke_test_limited_label_curve.csv ^
    > logs\smoke_test\%%D_llm_pdpl.log 2>&1

  %PYTHON_BIN% evaluate.py ^
    --checkpoint outputs\smoke_test\%%D\llm_pdpl\best.pt ^
    --data_file data\processed\%%D\test.csv ^
    --output_json outputs\smoke_test\%%D\llm_pdpl\eval_metrics.json ^
    --predictions_csv outputs\smoke_test\%%D\llm_pdpl\eval_predictions.csv ^
    > logs\smoke_test\%%D_evaluate.log 2>&1

  %PYTHON_BIN% run_baselines.py ^
    --data_dir data\processed\%%D ^
    --dataset_name %%D ^
    --output_dir outputs\smoke_test\baselines ^
    --baselines tfidf_lr ^
    --known_fake_ratio 0.20 ^
    --seed 42 ^
    --max_train_samples 500 ^
    --max_test_samples 200 ^
    --split_dir experiments\splits_smoke_test ^
    --result_file results\smoke_test_results.csv ^
    > logs\smoke_test\%%D_baseline.log 2>&1
)

%PYTHON_BIN% scripts\plot_results.py ^
  --main_results results\smoke_test_results.csv ^
  --baseline_results results\smoke_test_results.csv ^
  --limited_label_curve results\smoke_test_results.csv ^
  --ablation_results results\ablation_results.csv ^
  --prediction_glob "outputs\smoke_test\**\*predictions.csv" ^
  --figures_dir figures\smoke_test ^
  > logs\smoke_test\plot_results.log 2>&1
echo Smoke test finished. Logs are in logs\smoke_test\ and outputs are in outputs\smoke_test\.
