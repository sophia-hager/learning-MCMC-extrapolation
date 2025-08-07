from transformers import AutoModelForSequenceClassification, AutoTokenizer
from datasets import load_dataset
import datasets
import torch
import numpy as np
import json
from absl import app
from absl import flags

FLAGS = flags.FLAGS
flags.DEFINE_string('path', None, 'path')


def main(argv):
    del argv
    lines = open(FLAGS.path, 'r').readlines()
    split = len(lines)//2
    #evaluates the first half for positive, second half for negative, as is generated
    path = FLAGS.path+"inc"
    scorer_path = #PATH TO ORACLE SCORER HERE
    model = AutoModelForSequenceClassification.from_pretrained(scorer_path, num_labels=1).to("cuda")
    tok = AutoTokenizer.from_pretrained(scorer_path)
    model.eval()

    scores = []
    for line in lines:
        output = json.loads(line)["final"]
        i = tok(output, return_tensors='pt', truncation=True, max_length=512).to("cuda")
        score = model(i["input_ids"],attention_mask=i["attention_mask"])["logits"].item()
        scores.append(score)
    scores = np.array(scores)

    training = np.where(scores[:split]>=2.5, 1, 0)
    extrapolation = np.where(scores>=3.5, 1, 0)
    pos = sum(training)/split
    highpos = sum(extrapolation)/split
    print("POSITIVE:")
    print("in training:",pos )
    print("in extrap:", highpos)

    print("NEGATIVE:")
    training = np.where(scores[split:]<=1.5, 1, 0)
    extrapolation = np.where(scores<=0.5, 1, 0)
    neg = sum(training)/split
    highneg = sum(extrapolation)/split
    print("in training:",neg )
    print("in extrap:", highneg)

    print("average training:", (pos+neg)/2)
    print("average extrapolation:", (highpos+highneg)/2)

    

if __name__ == '__main__':
    app.run(main)
