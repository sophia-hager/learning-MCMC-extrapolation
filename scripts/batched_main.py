from absl import app
from absl import flags
from absl import logging

from ml_collections import config_flags

import torch
import json
from itertools import islice

from ebm import samplers
from ebm import proposals
from ebm import energy
from ebm import decoders
from ebm.utils import State
from ebm.utils import load_models
from ebm.utils import encode_for_mlm

from transformers import set_seed

FLAGS = flags.FLAGS
CONFIG = config_flags.DEFINE_config_file('config')

flags.DEFINE_string('input_path', None, 'JSON file with initial state')
flags.DEFINE_string('text_key', 'text', 'Key in JSON file to find text')
flags.DEFINE_string('reference_key', None, 'Key in JSON file to find reference (if applicable)')
flags.DEFINE_string('context_key', None, 'Key in JSON file to find context (if applicable)')
flags.DEFINE_integer('log_level', 0, 'Amount of logging (larger := more logging)')
flags.DEFINE_string('output_path', 'output.json', 'Where to write results')
flags.DEFINE_string('periodic_output_path', 'periodic.json', 'Store intermediate outputs')
flags.DEFINE_integer('save_interval', 50, 'Interval at which state is saved')
flags.DEFINE_string('output_mode', 'w', 'File output mode')
flags.DEFINE_integer('batch_size', 16, 'Batch size')
flags.DEFINE_boolean('compile', False, 'Use torch.compile')
flags.DEFINE_boolean('uniform_sampling', False, 'Jointly optimize sequence with uniform sampling')
flags.DEFINE_float('alpha', 1.0, 'Weighting on OPT fluency vs FUDGEd fluency')

flags.mark_flag_as_required('input_path')


def main(argv):
  del argv
  config = CONFIG.value
  models, expert_models = load_models(config, compile_graph=FLAGS.compile)
  texts = []
  refs = []
  ctxs = []
  idxs = []
  instances = []
  with open(FLAGS.input_path) as input_file:
    for line in input_file:
      record = json.loads(line)
      texts.append(record[FLAGS.text_key])
      if FLAGS.reference_key is not None:
        refs.append(record[FLAGS.reference_key])
        if FLAGS.uniform_sampling:
          idxs.append(-1)
        else:
          idxs.append(record["idx"])
      if FLAGS.context_key is not None and not FLAGS.uniform_sampling:
        ctxs.append(record[FLAGS.context_key])
      idxs.append(record["idx"])
      instances.append(record)
  logging.info("%i examples", len(texts))
  it = iter(texts)
  r = iter(refs)
  size = FLAGS.batch_size
  logging.info("Batch size: %i", size)
  references = list(iter(lambda: tuple(islice(r, size)), ()))
  r = iter(ctxs)
  contexts = list(iter(lambda: tuple(islice(r, size)), ()))
  r = iter(idxs)
  idx_it = list(iter(lambda: tuple(islice(r, size)), ()))
  ref_ind = 0
  ctx_ind = 0
  periodic_output_file = open(FLAGS.periodic_output_path, 'w')
  for chunk in iter(lambda: list(islice(it, size)), ()):
    if FLAGS.reference_key is not None:
      reference_embedding = references[ref_ind]
      idx = idx_it[ref_ind]
      ref_ind += 1
    else:
      reference_embedding = None
      print(idx_it)
      print(len(idx_it))
      print(ref_ind)
      idx = idx_it[ref_ind]
      ref_ind+=1

    # TODO: clunky
    if FLAGS.context_key is not None and not FLAGS.uniform_sampling:
      episode_context = contexts[ctx_ind]
      ctx_ind += 1
    else:
      episode_context = None
    initial_state = State(list(chunk))
    initial_text = initial_state.text.copy()
    initial_state.tokens = encode_for_mlm(initial_state.text, models[config.proposal.model_name]['tokenizer'])
    # TODO for t5 based proposals, where sequence length will be updated, the attention mask, padding etc. needs to be tracked
    if isinstance(initial_state.tokens, list):
      initial_state.tokens = [ii.to(device="cuda") for ii in initial_state.tokens]
    else:
      initial_state.tokens = initial_state.tokens.to(device="cuda")
    
    # if config.proposal.method == 'code-infill':
    #   initial_state.tokens = None # don't care about tokens here

    energy_func = energy.energy_func(config, expert_models,
                                     reference_state=initial_state,
                                     reference_embedding=reference_embedding,
                                     episode_context=episode_context,
                                     alpha=FLAGS.alpha,
                                     uniform_sample=FLAGS.uniform_sampling)
    
    
    if "prot" in config.proposal.model_name:
      logging.info("Running without set random seed")
    else:
      torch.manual_seed(config.seed)
      set_seed(config.seed)
      logging.info("RNG seed: %i", config.seed)
    config.seed+=1
    logging.info("Running MCMC for %i epochs", config.sampler.num_epochs)
    if "prot" in config.proposal.model_name:
      eos=  models[config.proposal.model_name]['tokenizer'].sep_token_id
    else:
      eos =  models[config.proposal.model_name]['tokenizer'].eos_token_id
    if FLAGS.log_level > 1:
      logging.info("Initial state:")
      for example in initial_state.text[:3]:
        logging.info(example)
    if config.sampler.method == 'metropolis-hastings':
      proposal_func = proposals.proposal_func(config, models,
                                              log_level=FLAGS.log_level)

      sample = samplers.metropolis_hastings(initial_state, energy_func,
                                            proposal_func, config, idx,
                                            eos,
                                            models[config.proposal.model_name]['tokenizer'],
                                            log_level=FLAGS.log_level,
                                            output_file=periodic_output_file,
                                            save_interval=FLAGS.save_interval,
                                            uniform_sampling=FLAGS.uniform_sampling)
    elif config.sampler.method == 'simple_sample':
      proposal_func = proposals.proposal_func(config, models,
                                              log_level=FLAGS.log_level)
      sample = samplers.simple_sample(initial_state, energy_func,
                                            proposal_func, config, idx,
                                            eos,
                                            models[config.proposal.model_name]['tokenizer'],
                                            log_level=FLAGS.log_level,
                                            output_file=periodic_output_file,
                                            save_interval=FLAGS.save_interval,
                                            uniform_sampling=FLAGS.uniform_sampling)
    else:
      raise ValueError(config.sampler.method)
    #assert len(sample) == config.sampler.num_iter - config.sampler.burn_in, len(sample)

    #import pdb; pdb.set_trace()
    result = decoders.decoder_func(config.decode)(sample)
    if FLAGS.log_level > 1:
      logging.info("Decoded state:")
      for example in result[:3]:
        logging.info(example)
    with open(FLAGS.output_path, 'a') as file_handle:
      for initial_text, decoded_output, idx_ in zip(initial_text, result, idx):
        out_d = {
            'initial_text': initial_text,
            'decoded_output': decoded_output,
        }
        if not FLAGS.uniform_sampling:
          out_d['idx'] = idx_
          file_handle.write(json.dumps(out_d, indent=4) + '\n')
        else:
          file_handle.write(json.dumps(out_d) + '\n')

  # For good measure
  periodic_output_file.close()


if __name__ == '__main__':
  app.run(main)
