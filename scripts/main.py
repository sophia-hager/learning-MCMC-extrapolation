from absl import app
from absl import flags
from absl import logging

from ml_collections import config_flags

import torch
import json

from ebm import samplers
from ebm import proposals
from ebm import energy
from ebm import decoders
from ebm.utils import State
from ebm.utils import load_models

FLAGS = flags.FLAGS
CONFIG = config_flags.DEFINE_config_file('config')

flags.DEFINE_string('initial_state', 'The meal tasted terrible.',
                    'Initial state of the sampler.')
flags.DEFINE_integer('log_level', 0, 'Amount of logging (larger := more logging)')
flags.DEFINE_string('output_path', 'output.json', 'Where to write results')
flags.DEFINE_string('output_mode', 'w', 'File output mode')
flags.DEFINE_string('input_file', None,
                    'JSON file with initial states (alternative to `initial_state`')


def main(argv):
  del argv
  config = CONFIG.value
  models, expert_models = load_models(config)
  initial_state = State([FLAGS.initial_state])
  energy_func = energy.energy_func(config, expert_models,
                                   reference_state=initial_state)
  #torch.manual_seed(config.seed)
  #logging.info("RNG seed: %i", config.seed)
  logging.info("Running MCMC for %i steps", config.sampler.num_iter)
  logging.info("Initial state: %s", initial_state)
  if config.sampler.method == 'metropolis-hastings':
    proposal_func = proposals.proposal_func(config, models,
                                            log_level=FLAGS.log_level)
    sample = samplers.metropolis_hastings(initial_state, energy_func,
                                          proposal_func, config.sampler,
                                          log_level=FLAGS.log_level)
  else:
    raise ValueError(config.sampler.method)
  assert len(sample) == config.sampler.num_iter - config.sampler.burn_in, len(sample)
  result = decoders.decoder_func(config.decode)(sample)
  logging.info(result)
  with open(FLAGS.output_path, FLAGS.output_mode) as file_handle:
    file_handle.write(json.dumps({
        'initial_state': str(initial_state),
        'decoded_output': str(result)
    }))


if __name__ == '__main__':
  app.run(main)
