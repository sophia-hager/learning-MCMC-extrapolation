from evaluate import load
from transformers import AutoTokenizer
import json
import numpy as np
from absl import app
from absl import flags
from tqdm import tqdm

FLAGS = flags.FLAGS
flags.DEFINE_string('path', None, 'path')
path = 'openai-community/gpt2-large'

def main(argv):
    del argv
    sent = []
    sent2 = []
    perplexity  = load('perplexity', module_type='measurement')
    results = []
    lines = open(FLAGS.path,'r').readlines()
    for line in tqdm(lines):
        if len(json.loads(line)["final"])>0:
            sent.append(json.loads(line)["final"])
            sent2.append(json.loads(line)["initial"])

    result_gen = perplexity.compute(data=sent, model_id=path)
    result_ref = perplexity.compute(data=sent2, model_id=path)
    percent_change = (np.array(result_gen['perplexities']) - np.array(result_ref['perplexities']))/np.array(result_ref['perplexities'])

    print(max(percent_change))
    print("fluency")
    print(percent_change.mean())
    print(np.median(percent_change))
    print()
if __name__ == '__main__':
    app.run(main)