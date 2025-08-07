from ml_collections import config_dict


def get_config():
  """ Default experiment configuration """
  
  config = config_dict.ConfigDict()
  config.seed = 42
  config.max_length = 10
  
  config.sampler = config_dict.ConfigDict()
  config.sampler.method = 'metropolis-hastings'
  config.sampler.num_iter = 50
  config.sampler.num_epochs = 1
  config.sampler.burn_in = 10

  config.proposal = config_dict.ConfigDict()
  config.proposal.method = 'mlm'
  config.proposal.prior = 'none'
  config.proposal.model_name = 'Rostlab/prot_t5_xl_uniref50'

  config.energy = config_dict.ConfigDict()
  config.energy.experts = ['stability', 'hamming']
  config.energy.weights = [500., 10.]
 
  config.energy.model_names = {
      'stability': #trained model path here ,
      'hamming': 'roberta-base'  # used for tokenizer
  }
  config.decode = config_dict.ConfigDict()
  config.decode.method = 'last-sample'

  return config
