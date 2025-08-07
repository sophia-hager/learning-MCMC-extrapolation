from absl import app
from absl import flags
import json
import os
import pandas as pd
import numpy as np

FLAGS = flags.FLAGS
flags.DEFINE_string('input_path', None, 'path to splits')
flags.mark_flag_as_required('input_path')


def main(argv):
  del argv
  dfs = []
  for suffix in os.listdir(FLAGS.input_path):
    try:
      if "eval" in suffix:
        dfs = dfs + [i for i in list(pd.read_csv(FLAGS.input_path+"/"+suffix+"/results_full.tsv", sep='\t')["ddG"])]
    except:
      print("Some not loaded")
  dfs = np.array(dfs)
  num_under_1 = np.where(dfs<=-1, 1, 0)
  num_under_25 = np.where(dfs<=-2.5, 1, 0)
  num_under_5 = np.where(dfs<=-5, 1, 0)
  num_under_6 = np.where(dfs<=-6, 1, 0)
  num_under_7 = np.where(dfs<=-7, 1, 0)
  print(str(len(dfs)),"were successful.")
  print("mean:", dfs.mean())
  print("max:", max(dfs))
  print("min:", min(dfs))
  print("Under -1:", sum(num_under_1)/len(dfs))
  print("Under -2.5:", sum(num_under_25)/len(dfs))
  print("Under -5:", sum(num_under_5)/len(dfs))
  print("Under -6:", sum(num_under_6)/len(dfs))
  print("Under -7:", sum(num_under_7)/len(dfs))
  top_1000 = np.sort(dfs)[:1000]
  top_100 = np.sort(dfs)[:100]
  print("1000:",top_1000.mean())
  print("100:", top_100.mean())

    

if __name__ == '__main__':
  app.run(main)