#!/usr/bin/env bash
set -e
python train.py \
  --data_dir data/my_reviews \
  --output_dir outputs/pdpl_roberta \
  --encoder_type transformer \
  --model_name roberta-base \
  --epochs 5 \
  --steps_per_epoch 200 \
  --batch_size 16 \
  --known_fake_ratio 0.2 \
  --gamma 0.3 \
  --use_projection \
  --use_reward_calibration
