from absl import flags, app, logging
import numpy as np
from tqdm import tqdm
import json
from sacrebleu import sentence_bleu, corpus_bleu
from sacrebleu.metrics import BLEU

flags.DEFINE_string('eval_data', None, 'jsonl formatted data to evaluate against')
flags.DEFINE_integer('reference_episode_length', 16, 'True text episode lengths')
flags.DEFINE_integer('generated_episode_length', 16, 'Generated text episode lengths')
flags.DEFINE_integer('max_length', 32, 'How much of post to truncate/pad to')

flags.mark_flag_as_required('eval_data')

FLAGS = flags.FLAGS

def main(argv):
  del argv
  bleu = BLEU()
  ngram_refs = []
  ngram_preds = []
  input_data = open(FLAGS.eval_data, 'r').readlines()
  indices = np.triu_indices(len(input_data))
  for m in range(0, len(indices[0])):
      i = indices[0][m]
      l = indices[1][m]
      if i!=l:
          ngram_refs+=(json.loads(input_data[i])["paraphrased"])
          ngram_preds+=(json.loads(input_data[l])["paraphrased"])
  print(len(ngram_refs), len(ngram_preds))
  print(bleu.corpus_score(hypotheses=ngram_preds, references=ngram_refs))


if __name__ == '__main__':
  app.run(main)