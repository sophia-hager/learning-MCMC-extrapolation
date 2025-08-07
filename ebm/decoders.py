def decoder_func(config):
  if config.method == 'last-sample':
    def func(sample):
      return sample[-1].text
  else:
    raise ValueError(config.method)

  return func
