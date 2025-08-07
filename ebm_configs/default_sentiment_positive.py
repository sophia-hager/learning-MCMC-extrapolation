from ml_collections import config_dict


def get_config():
  """ Default experiment configuration """
  
  config = config_dict.ConfigDict()
  config.seed = 42
  config.max_length = 10
  
  config.sampler = config_dict.ConfigDict()
  config.sampler.method = 'metropolis-hastings'
  config.sampler.num_iter = 50
  config.sampler.num_epochs = 8
  config.sampler.burn_in = 10

  config.proposal = config_dict.ConfigDict()
  config.proposal.method = 'mlm'
  config.proposal.prior = 'none'
  config.proposal.model_name = 'google-t5/t5-3b'
  config.proposal.window_length = 2

  config.energy = config_dict.ConfigDict()
  config.energy.direction = 1
  config.energy.experts = ['sentiment', 'hamming']
  config.energy.weights = [100000., 100.]
 
  config.energy.model_names = {
      'sentiment': #path to trained scorer ,
      'hamming': 'roberta-base'  # used for tokenizer
  }
  config.decode = config_dict.ConfigDict()
  config.decode.method = 'last-sample'

  config.evaluation = config_dict.ConfigDict()
  config.evaluation.metrics = ['gpt2-large', 'textattack/bert-base-uncased-yelp-polarity']
  config.evaluation.target_class = {
      'textattack/bert-base-uncased-yelp-polarity': 1
  }

  return config