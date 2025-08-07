#!/bin/bash

folder=$1
ending=$2

python foldx_stability_eval_new.py \
    --repair_pdb_dir #repaired dictionary path \
    --foldx_batch_size 500 \
    --foldx #path to downloaded foldx \
    --workers 4 \
    -i $folder/split.${ending}.tsv \
    -o $folder/eval_${ending}/