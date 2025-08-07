import argparse
import json

from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq, AutoModelForSeq2SeqLM

import os
import sys
path = os.getcwd()
sys.path.append(path)

from definition import load_model, load_tokenizer
from dataset import MCMCDataset
from absl import app
from absl import flags
import datasets

FLAGS = flags.FLAGS
flags.DEFINE_string('trajectory', None, 'trajectory')
flags.DEFINE_string('output_dir', None, 'where to write the model to')
flags.DEFINE_boolean('markov', False, "markov")
flags.DEFINE_integer('num_chains', 5, 'num_chains')
flags.DEFINE_list("neg_paths", None, "Paths to negative MCMC training periodic files")
flags.DEFINE_list("pos_paths", None, "Paths to positive MCMC training periodic files")
flags.DEFINE_list("val_neg_paths", None, "Paths to negative MCMC validation periodic files")
flags.DEFINE_list("val_pos_paths", None, "Paths to positive MCMC validation periodic files")
def load_config(config_file):
    """Load the configuration for this run."""


    config = {
        "output_dir": FLAGS.output_dir,
        "trajectory": FLAGS.trajectory,
        "markov": FLAGS.markov,
        "data_path_negative": FLAGS.neg_paths,
        "data_path_positive": FLAGS.pos_paths,
        "num_chains":FLAGS.num_chains
        
    }
    return config


def main(argv):
    del argv
    # load config
    config = load_config('todo.json')
    
    # load base model and tokenizer
    print('Loading tokenizer and model...', flush=True)
    #model = load_model()
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-base").to('cuda')
    tokenizer, model = load_tokenizer(model, trajectory=config["trajectory"])

    # convert to lora model for training
    #model = convert_to_lora_model(model)
    #model.print_trainable_parameters()
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    
    # load dataset
    print('Loading dataset...', flush=True)
    print('Trajectory:', config['trajectory'])
    dataset = MCMCDataset(config['data_path_negative'], tokenizer, trajectory=config['trajectory'], markov=config["markov"], prefix="make this negative: ", num_chains=config["num_chains"])
    positive_dataset = MCMCDataset(config['data_path_positive'], tokenizer, trajectory=config['trajectory'], markov=config["markov"], prefix="make this positive: ", num_chains=config["num_chains"])
    dataset.add(positive_dataset)

    val_dataset= MCMCDataset(FLAGS.val_neg_paths, tokenizer, validation=True, trajectory=config['trajectory'],  markov=config["markov"], prefix="make this negative: ", num_chains=config["num_chains"])
    val_dataset_positive = MCMCDataset(FLAGS.val_pos_paths, tokenizer, validation=True, trajectory=config['trajectory'],   markov=config["markov"], prefix="make this positive: ", num_chains=config["num_chains"])
    val_dataset.add(val_dataset_positive)

    
    # setup training args
    training_args = Seq2SeqTrainingArguments(
        auto_find_batch_size=True,
        learning_rate=1e-4,
        fp16=False,
        output_dir=config['output_dir'],
        logging_steps=100,
        num_train_epochs=8,
        save_strategy="epoch",
        evaluation_strategy="epoch"
    )

    # setup trainer
    trainer = Seq2SeqTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        args=training_args,
        data_collator=collator,
    )

    # train
    print("Starting training...")
    trainer.train()
if __name__ == '__main__':
    app.run(main)
    
    