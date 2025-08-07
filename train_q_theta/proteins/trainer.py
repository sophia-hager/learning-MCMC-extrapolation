import argparse
import json

from transformers import Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq

import os
import sys
from absl import app
from absl import flags

from definition import load_model, load_tokenizer
from lora import convert_to_lora_model
from dataset import MCMCDataset

FLAGS = flags.FLAGS
flags.DEFINE_string('trajectory', None, 'trajectory')
flags.DEFINE_string('output_dir', None, 'where to write the model to')
flags.DEFINE_boolean('markov', False, "markov")
flags.DEFINE_list("paths", None, "Paths to MCMC training periodic files")
flags.DEFINE_list("val_paths", None, "Paths to MCMC validation periodic files")

def load_config(config_file):
    """Load the configuration for this run."""

    config = {
        "output_dir": FLAGS.output_dir,
        "trajectory": FLAGS.trajectory
        "markov": FLAGS.markov
        "data_path": FLAGS.paths
        "val_path": FLAGS.val_paths
    }
    return config


def main(argv):
    del argv
    # load config
    config = load_config()
    
    # load base model and tokenizer
    print('Loading tokenizer and model...', flush=True)
    model = load_model()
    tokenizer, model = load_tokenizer(model, trajectory=config["trajectory"])

    # convert to lora model for training
    model = convert_to_lora_model(model)
    model.print_trainable_parameters()
    collator = DataCollatorForSeq2Seq(tokenizer, model=model)
    # load dataset
    print('Loading dataset...', flush=True)
    print('Trajectory:', config['trajectory'])
    dataset = MCMCDataset(config['data_path'], tokenizer, trajectory=config['trajectory'], markov=config["markov"])
    val_dataset = MCMCDataset(config['val_path'], tokenizer, trajectory=config['trajectory'], markov=config["markov"])
    # setup training args
    training_args = Seq2SeqTrainingArguments(
        auto_find_batch_size=True,
        learning_rate=2e-4,
        fp16=False,
        output_dir=config['output_dir'],
        logging_steps=100,
        num_train_epochs=1,
        save_strategy="epoch"
    )

    # setup trainer
    trainer = Seq2SeqTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        data_collator=collator,
    )

    # train
    print("Starting training...")
    trainer.train()
    
if __name__ == '__main__':
    app.run(main)
    