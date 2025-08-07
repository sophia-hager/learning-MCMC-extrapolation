from absl import logging
from datasets import load_dataset
from datasets import concatenate_datasets
from datasets import Dataset
import pandas as pd
import json
from transformers import AutoTokenizer
from tqdm import tqdm
import torch

from ebm.code_ebm.code_experiments import default_code_experiment

def get_data(experiment, test_mode=False, seed=42, reference_path=None):
  if experiment == 'yelp_sentiment_transfer':
    dataset = load_dataset('yelp_polarity', split="test")
    pos_dataset = dataset.filter(lambda example: example['label'] == 1)
    neg_dataset = dataset.filter(lambda example: example['label'] == 0)
    if test_mode:
      pos = pos_dataset.shard(num_shards=38, index=0)
      neg = neg_dataset.shard(num_shards=38, index=0)
    else:
      pos = pos_dataset.shard(num_shards=38, index=1)
      neg = neg_dataset.shard(num_shards=38, index=1)
    n_pos = len(pos)
    n_neg = len(neg)
    logging.info("%i positives; %i negatives", n_pos, n_neg)
    return concatenate_datasets([pos, neg]).shuffle(seed)
  elif experiment == 'yelp_sentiment_transfer_positive':
    dataset = load_dataset('yelp_polarity', split="test")
    # transfer from negative (0) to positive
    pos_dataset = dataset.filter(lambda example: example['label'] == 0)
    if test_mode:
      ds = pos_dataset.shard(num_shards=38, index=0)
    else:
      ds = pos_dataset.shard(num_shards=38, index=1)
    logging.info("%i examples", len(ds))
    return ds.shuffle(seed)
  elif experiment == 'fudge_style_transfer':
    tok = AutoTokenizer.from_pretrained("roberta-base")
    lines = open(reference_path, 'r').readlines()
    data = {}
    initial_states = []
    reference_embeddings = []
    for line in lines:
      l = json.loads(line)
      embedding = l["style_embedding"]
      text = l["generated"]
      for t in text:
        initial_states.append(t)
        reference_embeddings.append(embedding)
    tokens = tok(initial_states)
    data["text"] = initial_states
    data["reference"] = reference_embeddings
    data["tokens"] = tokens["input_ids"]
    data= pd.DataFrame(data=data)
    s = data["tokens"].str.len().sort_values(ascending=False).index
    data = data.reindex(s)
    data.index.name = "idx"
    dataset = Dataset.from_pandas(data.loc[:,["text","reference"]])
    return dataset
  elif experiment == 'fudge_episode_uniform_sampling':
    tok = AutoTokenizer.from_pretrained("roberta-base")
    lines = open(reference_path, 'r').readlines()
    data = {}
    initial_states = []
    reference_embeddings = []
    for line in lines:
      l = json.loads(line)
      embedding = l["style_embedding"]
      text = l["generated"]
      episode_samples = []
      for t in text:
        episode_samples.append(t)
      reference_embeddings.append(embedding)
      initial_states.append(episode_samples)
    data["text"] = initial_states
    data["reference"] = reference_embeddings
    data= pd.DataFrame(data=data)
    data.index.name = "idx"
    dataset = Dataset.from_pandas(data.loc[:,["text","reference"]])
    return dataset

  elif experiment == 'fudge_style_transfer_episode_scoring':
    tok = AutoTokenizer.from_pretrained("roberta-base")
    lines = open(reference_path, 'r').readlines()
    data = {}
    initial_states = []
    episode_context = []
    reference_embeddings = []
    for line in lines:
      l = json.loads(line)
      embedding = l["style_embedding"]
      text = l["generated"]
      for i, t in enumerate(text):
        initial_states.append(t)
        context = (text[:i], text[i + 1:])
        episode_context.append(context)
        reference_embeddings.append(embedding)
    tokens = tok(initial_states)
    data["text"] = initial_states
    data["reference"] = reference_embeddings
    data["context"] = episode_context
    data["tokens"] = tokens["input_ids"]
    data= pd.DataFrame(data=data)
    s = data["tokens"].str.len().sort_values(ascending=False).index
    data = data.reindex(s)
    data.index.name = "idx"
    dataset = Dataset.from_pandas(data.loc[:,["text","reference","context"]])
    return dataset
  elif experiment == 'subreddit_style_transfer':
    tok = AutoTokenizer.from_pretrained("roberta-base")
    lines = open(reference_path, 'r').readlines()
    data = {}
    initial_states = []
    reference_embeddings = []
    for line in lines:
      l = json.loads(line)
      embedding = l["style_embedding"]
      text = l["content_body"].split('<|endoftext|>')
      for t in text:
        initial_states.append(t)
        reference_embeddings.append(embedding)
    tokens = tok(initial_states)
    data["text"] = initial_states
    data["reference"] = reference_embeddings
    data["tokens"] = tokens["input_ids"]
    data= pd.DataFrame(data=data)
    s = data["tokens"].str.len().sort_values(ascending=False).index
    data = data.reindex(s)
    data.index.name = "idx"
    dataset = Dataset.from_pandas(data.loc[:,["text","reference"]])
    return dataset
  elif experiment == 'subreddit_style_transfer_episode_scoring':
    tok = AutoTokenizer.from_pretrained("roberta-base")
    lines = open(reference_path, 'r').readlines()
    data = {}
    initial_states = []
    episode_context = []
    reference_embeddings = []
    for line in lines:
      l = json.loads(line)
      embedding = l["style_embedding"]
      text = l["content_body"].split('<|endoftext|>')
      for i, t in enumerate(text):
        initial_states.append(t)
        context = (text[:i], text[i + 1:])
        episode_context.append(context)
        reference_embeddings.append(embedding)
    tokens = tok(initial_states)
    data["text"] = initial_states
    data["reference"] = reference_embeddings
    data["context"] = episode_context
    data["tokens"] = tokens["input_ids"]
    data= pd.DataFrame(data=data)
    s = data["tokens"].str.len().sort_values(ascending=False).index
    data = data.reindex(s)
    data.index.name = "idx"

    dataset = Dataset.from_pandas(data.loc[:,["text","reference","context"]])
    return dataset
  elif experiment == 'uniform_subreddit_style_transfer_episode_scoring':
    tok = AutoTokenizer.from_pretrained("roberta-base")
    lines = open(reference_path, 'r').readlines()
    data = {}
    initial_states = []
    reference_embeddings = []
    for line in lines:
      l = json.loads(line)
      embedding = l["style_embedding"]
      text = l["content_body"].split('<|endoftext|>')
      episode_samples = []
      for i, t in enumerate(text):
        episode_samples.append(t)
      reference_embeddings.append(embedding)
      initial_states.append(episode_samples)
    data["text"] = initial_states
    data["reference"] = reference_embeddings
    data= pd.DataFrame(data=data)
    data.index.name = "idx"

    dataset = Dataset.from_pandas(data.loc[:,["text","reference"]])
    return dataset
  elif experiment == "ace2":
    data = {}
    if test_mode==True:
      wildtype = ' '.join("STIEEQAKTFLDKFNHEAEDLFYQSSLASWNYNTNITEENVQNMNNAGDKWSAFLKEQSTLAQMYPLQEIQNLTVKLQLQALQ")
    else:
      wildtype = ' '.join("STIEEQAKTFLDKFNHEAEDLFYQSSKASWGYNTNITEENVQNMNNAGDKWSAFLKEQKTSAQMIPLNEIQNMTVKLQLQALQ")
    data["text"] = [wildtype]*10000
    idxs = range(10000)
    data["idx"] = idxs
    data= pd.DataFrame(data=data)
    dataset = Dataset.from_pandas(data.loc[:,["idx","text"]])
    return dataset
  elif experiment== "code":
    return default_code_experiment(test_mode, seed, reference_path)
  elif experiment== "sentiment":
    if test_mode:
      data = {"text":[]}
      lines = open("data/sentiment_test_1.jsonl").readlines()
      for l in lines:
        data["text"].append(l.strip())
      idxs = range(2000)
      data["idx"] = list(idxs)
      data= pd.DataFrame(data=data)
      dataset = Dataset.from_pandas(data.loc[:,["idx","text"]])
      return dataset
      
    else:
      tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-3b")
      raw_datasets = load_dataset(
          "yelp_review_full"
      )
      dataset = raw_datasets['train'].filter(lambda example: example['label']<4 and example['label']>0).shuffle(seed=42).shard(num_shards=2,index=1)
      dataset = dataset.remove_columns("label")

      def preprocess_function(examples):
        text = tokenizer(examples["text"], return_tensors='pt')["input_ids"]
        examples["length"] = text.shape[1]
        return examples
      dataset = dataset.map(preprocess_function, batched=False)
      dataset = dataset.filter(lambda example: example['length']<=64)
      dataset = dataset.remove_columns("length")
      new_column = list(range(len(dataset)))
      dataset = dataset.add_column("idx", new_column)
      return dataset

  else:
    raise ValueError(experiment)
