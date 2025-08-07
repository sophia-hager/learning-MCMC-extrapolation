#!/bin/bash

export TASK_NAME=ace2_disc

python train_q_theta/train_scorer.py \
  --model_name_or_path Rostlab/prot_bert \
  --dataset_name $TASK_NAME \
  --do_train \
  --do_eval \
  --evaluation_strategy steps \
  --eval_steps 2000 \
  --save_strategy steps \
  --save_steps 2000 \
  --max_seq_length 128 \
  --per_device_train_batch_size 16 \
  --learning_rate 3e-6 \
  --weight_decay 0.00001 \
  --num_train_epochs 15 \
  --output_dir train_q_theta/proteins \
  --cache_dir train_q_theta/proteins \
  --load_best_model_at_end
