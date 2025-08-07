#!/usr/bin/env bash

set -e
set -u
OUTPUT_DIR= $1
CONFIG_PATH="ebm_configs/default_gene.py"
python3 scripts/qsub.py \
	--experiment ace2 \
	--expt_dir ${OUTPUT_DIR} \
	--config_path ${CONFIG_PATH} \
	--save_interval 1 \
	--num_shards 4 

#eof