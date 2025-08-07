# Extrapolative Generation for Protein Engineering
We here provide code to replicate our results on the sentiment task. Much of this code is based on code from ["Extrapolative Controlled Sequence Generation via Iterative Refinement" by Padmakumar et al.](https://github.com/vishakhpk/iter-extrapolation/tree/main/sentiment); we replicate it here for convenience.


## Training scorer
```
bash run_train_scorer
```

## Running MCMC
```
bash scripts/qsub-sentiment_neg.sh <output_negative_sequence_path_here>
bash scripts/qsub-sentiment_pos.sh <output_positive_sequence_path_here>
```
## Training generative model
```
python3 train_q_theta/sentiment/trainer.py --trajectory=first_last --neg_paths=<list_of_negative_MCMC_training_files> --pos_paths=<list_of_negative_MCMC_training_files> --val_neg_paths = <list_of_negative_MCMC_validation_files> --val_pos_paths = <list_of_positive_MCMC_validation_files> --output_dir=<path_to_save_trained_model>
```
## Generation
To generate and evaluate
```
bash train_q_theta/sentiment/gen_base.sh <path_to_write_modified_sentences> data/sentiment_test_1.jsonl <path_to_trained_model>
```
