from sentence_transformers import SentenceTransformer, util
import torch
import json
import numpy as np
from absl import app
from absl import flags

FLAGS = flags.FLAGS
flags.DEFINE_string('path', None, 'path')

def main(argv):
    del argv

    sbert = SentenceTransformer("all-mpnet-base-v2").to("cuda")
    lines = open(FLAGS.path,'r').readlines()
    result = []
    for l in lines:
        embeddings_gen = sbert.encode(json.loads(l)["final"], convert_to_tensor=True).to("cuda")
        embeddings_ref = sbert.encode(json.loads(l)["initial"], convert_to_tensor=True).to("cuda")
        cosine_scores = torch.diagonal(util.cos_sim(embeddings_gen, embeddings_ref), 0)
        result.append(cosine_scores.cpu())
    r = np.array(result)
    print(r.mean())
    print(r.std())

if __name__ == '__main__':
    app.run(main)

