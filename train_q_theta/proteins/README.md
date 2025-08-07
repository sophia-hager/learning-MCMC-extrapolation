# Extrapolative Generation for Protein Engineering
We here provide code to replicate our results on the ACE2 protein engineering task. Much of this code is based on code from ["Extrapolative Controlled Sequence Generation via Iterative Refinement" by Padmakumar et al.](https://github.com/vishakhpk/iter-extrapolation/tree/main/ace2); we replicate it here for convenience.

## Data
Obtain the `.pkl` ACE2 data file from [the Genhance repository](https://github.com/salesforce/genhance). Once downloaded, run `python3 create_scorer_dataset.py <path_to_pkl_file> data` to save the formatted dataset to the data folder. 

## Training scorer
```
bash run_train_scorer
```

## Running MCMC
```
bash scripts/qsub-ace2-test.sh <output_sequence_path>
```
## Training generative model
```
python3 train_q_theta/proteins/trainer.py --trajectory=energy --num_chains=4 --paths=<list_of_MCMC_training_files> --val_paths=<list_of_MCMC_validation_files> --output_dir=<path_to_save_trained_model>
```
## Generation
To generate 10,000 mutants, as done in the paper:
```
python3 train_q_theta/proteins/gen_w_lora.py --model=<path_to_trained_model> --trajectory=energy --num_to_gen=10000
```
## Evaluation
Evaluation using FoldX requires a python script, `foldx_stability_eval_new.py` created by Chan et al. for their paper ["Deep Extrapolation for Attribute-Enhanced Generation"](https://arxiv.org/abs/2107.02968). We call this script from `eval/eval.sh`; this shell script requires a path to the downloaded foldX binary (available [here](https://foldxsuite.crg.eu)) and to a repaired pdb directory (available [here](https://drive.google.com/file/d/1JhXU8Up_ubOFjia9eFB99U8YISxrtf5z/view) with thanks to Padmakumar et al.). For parallelization, we create `eval/split-eval.sh`, which takes in a tsv file and a batch size and runs evaluation for each split. 

After these finish running:
```
python3 eval/summary.py --input_path=<directory_to_splits>
```

