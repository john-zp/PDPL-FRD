#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASETS=("amazon_cg_or" "bfrd_bengali" "vispamreviews" "ott_op_spam_corpus" "difraud_product_reviews")
RATIOS=("0.05" "0.10" "0.20" "0.40" "1.00")
SEEDS=("42" "2024" "2025")
BASELINES=("tfidf_lr" "tfidf_svm" "tfidf_rf" "tfidf_xgb" "tfidf_lgbm" "textcnn" "bilstm" "limited_supervised" "pseudo_labeling" "self_training" "bert" "roberta" "deberta")
VARIANTS=("full" "no_llm_features" "no_disentanglement" "no_projection" "no_progressive_mining" "no_reward_calibration" "no_preference_loss")

echo "# Main experiments"
for DATASET in "${DATASETS[@]}"; do
  for RATIO in "${RATIOS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      OUT="outputs/main/${DATASET}/ratio_${RATIO}_seed_${SEED}"
      echo "${PYTHON_BIN} train.py --data_dir data/processed/${DATASET} --dataset_name ${DATASET} --method_name LLM-PDPL --variant full --output_dir ${OUT} --encoder_type transformer --model_name roberta-base --epochs 5 --steps_per_epoch 200 --batch_size 16 --eval_batch_size 32 --known_fake_ratio ${RATIO} --seed ${SEED} --no_save_checkpoint --result_file results/main_results.csv > logs/main_${DATASET}_ratio_${RATIO}_seed_${SEED}.log 2>&1"
    done
  done
done

echo "# Baselines"
for DATASET in "${DATASETS[@]}"; do
  for RATIO in "${RATIOS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      echo "${PYTHON_BIN} run_baselines.py --data_dir data/processed/${DATASET} --dataset_name ${DATASET} --output_dir outputs/baselines --baselines ${BASELINES[*]} --known_fake_ratio ${RATIO} --seed ${SEED} --epochs 3 --batch_size 32 --skip_existing --result_file results/baseline_results.csv > logs/baselines_${DATASET}_ratio_${RATIO}_seed_${SEED}.log 2>&1"
    done
  done
done

echo "# Ablations"
for DATASET in "${DATASETS[@]}"; do
  for RATIO in "${RATIOS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      for VARIANT in "${VARIANTS[@]}"; do
        FLAGS=""
        case "${VARIANT}" in
          no_llm_features) FLAGS="--no_llm_features" ;;
          no_disentanglement) FLAGS="--no_disentanglement" ;;
          no_projection) FLAGS="--no_projection" ;;
          no_progressive_mining) FLAGS="--no_progressive_mining" ;;
          no_reward_calibration) FLAGS="--no_reward_calibration" ;;
          no_preference_loss) FLAGS="--no_preference_loss" ;;
        esac
        OUT="outputs/ablations/${DATASET}/${VARIANT}_ratio_${RATIO}_seed_${SEED}"
        echo "${PYTHON_BIN} train.py --data_dir data/processed/${DATASET} --dataset_name ${DATASET} --method_name LLM-PDPL --variant ${VARIANT} --output_dir ${OUT} --encoder_type transformer --model_name roberta-base --epochs 5 --steps_per_epoch 200 --batch_size 16 --eval_batch_size 32 --known_fake_ratio ${RATIO} --seed ${SEED} --no_save_checkpoint --result_file results/ablation_results.csv ${FLAGS} > logs/ablation_${DATASET}_${VARIANT}_ratio_${RATIO}_seed_${SEED}.log 2>&1"
      done
    done
  done
done

echo "# Limited-label curves"
for DATASET in "${DATASETS[@]}"; do
  for RATIO in "${RATIOS[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      OUT="outputs/limited_label/${DATASET}/ratio_${RATIO}_seed_${SEED}"
      echo "${PYTHON_BIN} train.py --data_dir data/processed/${DATASET} --dataset_name ${DATASET} --method_name LLM-PDPL --variant full --output_dir ${OUT} --encoder_type transformer --model_name roberta-base --epochs 5 --steps_per_epoch 200 --batch_size 16 --eval_batch_size 32 --known_fake_ratio ${RATIO} --seed ${SEED} --no_save_checkpoint --result_file results/main_results.csv --limited_curve_file results/limited_label_curve.csv > logs/limited_label_${DATASET}_ratio_${RATIO}_seed_${SEED}.log 2>&1"
    done
  done
done
