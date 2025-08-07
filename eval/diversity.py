from absl import app
from absl import flags
import json
import os
import pandas as pd
import numpy as np

FLAGS = flags.FLAGS
flags.DEFINE_string('input_path', None, 'tsv file')
flags.mark_flag_as_required('input_path')


def main(argv):
  d = {}
  del argv
  dfs = []
  for suffix in os.listdir(FLAGS.input_path):
    try:
      if "eval" in suffix:
        dfs = dfs + [i for i in list(pd.read_csv(FLAGS.input_path+"/"+suffix+"/results_full.tsv", sep='\t')["MT_seq"])]
    except:
      print("Some not loaded")
  print((len(list(set(dfs)))/len(dfs))*100, "% are unique.")


    

if __name__ == '__main__':
  app.run(main)