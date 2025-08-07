#!/usr/bin/env bash

set -e
set -u
OUTPUT_DIR= $1
CONFIG_PATH="ebm_configs/default_sentiment_positive.py"

python3 scripts/qsub.py \
	--experiment sentiment \
	--expt_dir ${OUTPUT_DIR} \
	--config_path ${CONFIG_PATH} \
	--num_shards 6 \
	--save_interval 1 \
	--batch_size 32 

#eof