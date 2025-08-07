from absl import logging
import einops
import torch
from torch.distributions.categorical import Categorical
from ebm.utils import vector_gather
from ebm.utils import State
from ebm.utils import sequence_length, sequence_length_autoregressive
import pdb
import numpy as np
import copy

from ebm.code_ebm.code_proposals import code_proposal

def get_labels(pos_tagger, config):
  ids = pos_tagger.config.label2id
  weights = config.proposal.prior_pos_weights
  d = {}
  for idx, k in enumerate(ids.keys()):
    d[k] = weights[idx]
  return d


def zip_text_prot(tokenizer, masked_ids, generated):
  if tokenizer.mask_token_id ==30:
    _, masked_locations = torch.where(masked_ids==30)
  else:
    _, masked_locations = torch.where(masked_ids >= 32000)
  masked_locations = masked_locations.to('cuda')
  new_strings = []
  for i in range(len(masked_ids)):
    curr_mask_ids = masked_ids[i].to('cuda')
    # torch doesn't like catting empty tensors
    if len(generated[i]) > 0:
      new_tensor = torch.cat([curr_mask_ids[:masked_locations[i]], generated[i].to('cuda'), curr_mask_ids[masked_locations[i]+1:]])
    else:
      new_tensor = torch.cat([curr_mask_ids[:masked_locations[i]], curr_mask_ids[masked_locations[i]+1:]])
    #pdb.set_trace()
    new_strings.append(tokenizer.decode(new_tensor, skip_special_tokens=True))
  #pdb.set_trace()
  return tokenizer(new_strings,
                   truncation=True,
                   padding=True,
                   return_tensors='pt').to('cuda')


def t5_post_process_prot(seq2seqoutput, toks_to_break, indices=None):
  decoded_sequences = seq2seqoutput.sequences
  scores = seq2seqoutput.scores
  all_sequences = []
  all_scores = []
  if indices is None:
    for outer_idx, seq in enumerate(decoded_sequences):
      track = False
      infilled_sequence = []
      infilled_scores = []
      for idx, token in enumerate(seq):
        if track:
          if token in toks_to_break:
            track = False
            break
          infilled_sequence.append(token)
          infilled_scores.append(scores[idx-1][outer_idx][token])
        else:
          if token in [32099, 32098, 30]:
            track=True
      all_sequences.append(torch.tensor(infilled_sequence))
      all_scores.append(torch.tensor(infilled_scores))
      return all_sequences, all_scores
  else:
    for outer_idx, seq in enumerate(decoded_sequences):
      track = False
      infilled_sequence = [seq[indices[outer_idx]]]
      infilled_scores = [scores[indices[outer_idx]-1][outer_idx][infilled_sequence[0]]]
      all_sequences.append(torch.tensor(infilled_sequence))
      all_scores.append(torch.tensor(infilled_scores))
    return all_sequences, all_scores
  


def t5_post_process_bwd_prot(seq2seqoutput, labels, toks_to_break):
  
  l = seq2seqoutput.logits
  decoded_sequences = labels
  
  all_sequences = []
  all_scores = []
  for outer_idx, seq in enumerate(decoded_sequences):
    track = False
    infilled_sequence = []
    infilled_scores = []
    for idx, token in enumerate(seq):
      if track:
        if token in toks_to_break:
          track = False
          break
        infilled_sequence.append(token)
        infilled_scores.append(l[outer_idx][idx][token])
      else:
        if token in toks_to_break:
          track=True
    all_sequences.append(torch.tensor(infilled_sequence))
    all_scores.append(torch.tensor(infilled_scores))
  return all_sequences, all_scores
  
def zip_text(tokenizer, masked_ids, generated):
  _, masked_locations = torch.where(masked_ids >= 32000)
  masked_locations = masked_locations.to('cuda')
  new_strings = []
  for i in range(len(masked_ids)):
    curr_mask_ids = masked_ids[i].to('cuda')
    # torch doesn't like catting empty tensors
    if len(generated[i]) > 0:
      new_tensor = torch.cat([curr_mask_ids[:masked_locations[i]], generated[i].to('cuda'), curr_mask_ids[masked_locations[i]+1:]])
    else:
      new_tensor = torch.cat([curr_mask_ids[:masked_locations[i]], curr_mask_ids[masked_locations[i]+1:]])
    #pdb.set_trace()
    new_strings.append(tokenizer.decode(new_tensor, skip_special_tokens=True))
  #pdb.set_trace()
  return tokenizer(new_strings,
                   truncation=True,
                   padding=True,
                   return_tensors='pt').to('cuda')


def t5_post_process(seq2seqoutput):
  decoded_sequences = seq2seqoutput.sequences
  scores = seq2seqoutput.scores
  all_sequences = []
  all_scores = []
  for outer_idx, seq in enumerate(decoded_sequences):
    track = False
    infilled_sequence = []
    infilled_scores = []
    for idx, token in enumerate(seq):
      if track:
        if token >= 32000 or token == 1 or token == 0:
          track = False
          break
        infilled_sequence.append(token)
        infilled_scores.append(scores[idx-1][outer_idx][token])
      else:
        if token >= 32000:
          track=True
    all_sequences.append(torch.tensor(infilled_sequence))
    all_scores.append(torch.tensor(infilled_scores))
  return all_sequences, all_scores


def t5_post_process_bwd(seq2seqoutput, labels):
  l = seq2seqoutput.logits
  decoded_sequences = labels
  
  all_sequences = []
  all_scores = []
  for outer_idx, seq in enumerate(decoded_sequences):
    track = False
    infilled_sequence = []
    infilled_scores = []
    for idx, token in enumerate(seq):
      if track:
        if token >= 32000:
          track = False
          break
        infilled_sequence.append(token)
        infilled_scores.append(l[outer_idx][idx][token])
      else:
        if token >= 32000:
          track=True
    all_sequences.append(torch.tensor(infilled_sequence))
    all_scores.append(torch.tensor(infilled_scores))
  return all_sequences, all_scores


def tag_text(raw_text, proposal_tokenizer, pos_tokenizer, pos_tagger):
  import tokenizations as ttk
  #assert pos_tagger.device == torch.device('cuda')
  tagmap = pos_tagger.config.id2label
  tokenized = pos_tokenizer(raw_text, padding=True, return_tensors='pt').to('cuda')
  proposal_tokenized = proposal_tokenizer(raw_text, padding=True, return_tensors='pt').to('cuda')

  tokenized_string = [pos_tokenizer.tokenize(ii, add_special_tokens=True) for ii in raw_text]
  proposal_tokenized_string = [proposal_tokenizer.tokenize(ii, add_special_tokens=True) for ii in raw_text]
  
  # tagger inference, get argmaxed values
  output = pos_tagger(**tokenized)[0]

  argmax = torch.argmax(output, dim=-1)
  tags = []
  for i_idx, i in enumerate(argmax):
    sample_tags = []
    for j_idx, j in enumerate(i):
      if tokenized['attention_mask'][i_idx][j_idx] == 0:
        break
      sample_tags.append(tagmap[j.item()])
    tags.append(sample_tags)
  # run alignment
  aligned_tokenized = []
  for x, y in zip(tokenized_string, proposal_tokenized_string):
    aligned_tokenized.append(ttk.get_alignments(x, y)[1]) 
  aligned_samples = []
  for i_idx, i in enumerate(aligned_tokenized):
    aligned_tags = []
    for j in i:
      curr_token_tags = []
      for k in j:
        curr_token_tags.append(tags[i_idx][k])
      aligned_tags.append(curr_token_tags)
    aligned_samples.append(aligned_tags)
  # assert and merge tokens, eventually we'll need to catch this exception for edge cases
  cleaned_tokens = []
  for i in aligned_samples:
    curr_tokens = []
    for j in i:
      if len(j) == 0:
        # taggin unks with foreign for now
        curr_tag = 'FW'
      else:
        curr_tag = j[0]
        #for k in j:
        #  if curr_tag != k:
        #    pdb.set_trace()
      curr_tokens.append(curr_tag)
    cleaned_tokens.append(curr_tokens)

  return cleaned_tokens

def mlm_proposal(config, inputs, model, mask_token_id, eos_token_id, exclude_ids, log_level=0, mlm_tokenizer=None, pos_tagger=None, pos_tokenizer=None):
  current_input_ids = inputs['input_ids'].cpu()
  window_length=1
  if config.proposal.prior == 'pos_weighted':
    raw_text = mlm_tokenizer.batch_decode(current_input_ids,
                                          skip_special_tokens=True)
    weights = get_labels(pos_tagger, config)
    tags = tag_text(raw_text, mlm_tokenizer, pos_tokenizer, pos_tagger)
    priors = []
    
    window_length = np.random.randint(1,4)
    if window_length > 1 and config.proposal.prior == 'pos_weighted':
      for i in range(len(tags)):
        curr_tags = tags[i]
        probs = []
        for j in curr_tags:
          probs.append(weights[j])
        #adjust tags for window length
        for j in range(len(curr_tags)):
          if j + window_length > len(curr_tags):
            probs[j] = -np.inf
            continue
          curr_window = curr_tags[j:j+window_length]
          # todo remove hard coded POS tags 
          if 'NN' in curr_window or 'NNS' in curr_window or 'NNP' in curr_window or 'NNPS' in curr_window:
            probs[j] = -np.inf

        try:
          priors.append(torch.distributions.categorical.Categorical(probs=torch.nn.functional.softmax(torch.tensor(probs[:-1-window_length]))))
        except:
          priors.append(torch.distributions.categorical.Categorical(probs=torch.nn.functional.softmax(torch.tensor([1. for i in range(len(probs) - 1)]))))
        
      # we need to re-adjust our priors to ensure 
    else:
      for i in tags:
        probs = []
        for j in i:
          probs.append(weights[j])
        try:
          priors.append(torch.distributions.categorical.Categorical(probs=torch.nn.functional.softmax(torch.tensor(probs[:-1]))))
        except:
          priors.append(torch.distributions.categorical.Categorical(probs=torch.nn.functional.softmax(torch.tensor([1. for i in range(len(probs) - 1)]))))
    
  batch_size = current_input_ids.shape[0]
  exclude_ids=list(filter(lambda item: item is not None, exclude_ids))
  if config.proposal.model_name in ['roberta-base']:
    # Sample positions to resample
    max_length, _, _ = sequence_length(inputs, eos_token_id)
    indices = []
    old_token_id = []
    for i in range(batch_size):
      if config.proposal.prior == 'pos_weighted':
        assert batch_size == len(priors)
        resample_index = priors[i].sample()
        # test
      else:
        resample_index = torch.randint(1, max_length[i], (1,))
      indices.append(resample_index)
      old_token_id.append(current_input_ids[i][resample_index])
    indices = torch.LongTensor(indices)
    old_token_id = torch.LongTensor(old_token_id)

    # Create masked version of the inputs
    masked_input_ids = torch.clone(current_input_ids)
    for j in range(masked_input_ids.shape[0]):
      resample_index = indices[j]
      masked_input_ids[j][resample_index] = mask_token_id

    # Run the masked examples through the language model
    device = model.device
    proposed_state = {
        'input_ids': masked_input_ids.to(device),
        'attention_mask': inputs['attention_mask']
    }
    with torch.no_grad():
      with torch.cuda.amp.autocast(enabled=True):
        forward = model(**proposed_state)

    # Gather logits corresponding to the sampled positions
    logits = vector_gather(forward['logits'], indices.to(forward['logits'].device)).float().cpu()
    #import pdb; pdb.set_trace()
    # Forward proposal
    forward_logits = logits.clone()
    forward_logits[:, old_token_id] = -float("inf")
    forward_logits[:, exclude_ids] = -float("inf")
    proposal_dist = Categorical(logits=forward_logits)

    # Sample proposed new assignment
    new_token_id = proposal_dist.sample()

    # Backward proposal
    backward_logits = logits.clone()
    backward_logits[:, new_token_id] = -float("inf")
    backward_logits[:, exclude_ids] = -float("inf")
    backward_dist = Categorical(logits=backward_logits)

    # Candidate new sampler state
    proposed_ids = torch.clone(current_input_ids)
    for i in range(batch_size):
      resampled_index = indices[i]
      proposed_ids[i][resampled_index] = new_token_id[i]

    # Evaluate forward and reverse log-probability
    log_prob_new = proposal_dist.log_prob(new_token_id)
    log_prob_old = backward_dist.log_prob(old_token_id)

    return proposed_ids, log_prob_new, log_prob_old
  
  elif 'prot' in config.proposal.model_name.lower():
    # need to remove this hard code
   
    max_length, _, _ = sequence_length(inputs, eos_token_id)
    indices = []
    old_token_id = []
    for i in range(batch_size):
      # t5 noising span
      #mask_length = torch.randint(2, 6, (1,))
      if config.proposal.prior == 'pos_weighted':
        assert batch_size == len(priors)
        resample_index = priors[i].sample()
        #import pdb; pdb.set_trace()
      else:
        if max_length[i] == 1:
          resample_index = 0
        else:
          resample_index = torch.randint(1, max_length[i]-1, (1,))
          if 'prot' in config.proposal.model_name:
            while resample_index>=32 and resample_index<=39:
              resample_index = torch.randint(1, max_length[i], (1,))
      indices.append(resample_index)
      #old_token_id.append(current_input_ids[i][resample_index])
      old_token_id.append(current_input_ids[i][resample_index:resample_index+window_length])
    indices = torch.LongTensor(indices)
    #import pdb; pdb.set_trace()
    #old_token_id = torch.LongTensor(old_token_id)
    old_token_id = torch.stack(old_token_id)
    #pdb.set_trace()
     # Create masked version of the inputs
    masked_input_ids = torch.clone(current_input_ids)
    adjusted_masked_input_ids = []
    label_ids = []
    if "prot" in config.proposal.model_name:
      mask_1 = 0
      mask_2 = 1
      mask_3 = 30
      toks_to_break = [28,29,30, 0, 1]
      inds_fwd = indices
    else:
      mask_1 = 32099
      mask_2 = 32098
      mask_3 = 32099
      toks_to_break = [32099, 32098, 0, 1]
      inds_fwd=None
    for j in range(masked_input_ids.shape[0]):
      resample_index = indices[j]
      masked_input_ids[j][resample_index] = mask_3
      adjusted_masked_input_ids.append(torch.cat([masked_input_ids[j][:resample_index+1], masked_input_ids[j][resample_index+window_length:]])
                                    )
      to_append = [mask_1]
      for k in old_token_id[j]:
        to_append.append(k.item())
      to_append.append(mask_2)
      label_ids.append(to_append)
      #label_ids.append([32099, old_token_id[j].item(), 32098])
    label_ids = torch.LongTensor(label_ids)
    masked_input_ids = torch.stack(adjusted_masked_input_ids)
    #pdb.set_trace()
    # Run the masked examples through the language model
    device = model.device
    proposed_state = {
        'input_ids': masked_input_ids.to(device)
        #'attention_mask': inputs['attention_mask']
    }
    revised_attention_mask = (masked_input_ids != 0).to(torch.int64).to(device)
    #import pdb; pdb.set_trace()
    with torch.no_grad():
      with torch.cuda.amp.autocast(enabled=True):
        #mport pdb; pdb.set_trace()
        forward = model.generate(**proposed_state,
                                 do_sample=True,
                                 #top_k=50,
                                 #temperature=1.5,
                                 #top_p=0.92,
                                 num_beams=1,
                                 output_scores=True,
                                 return_dict_in_generate=True,
                                 max_length=128)
        forward_labels = model.forward(**proposed_state, attention_mask=revised_attention_mask, labels=label_ids.to(device))
        #forward_labels = model.forward(**proposed_state, attention_mask=inputs['attention_mask'], labels=label_ids.to(device))
    #pdb.set_trace()
    fwd_sequences, fwd_scores = t5_post_process_prot(forward, toks_to_break, indices=inds_fwd)
    bwd_sequences, bwd_scores = t5_post_process_bwd_prot(forward_labels, label_ids, toks_to_break)
    re_tokenized_fwd_ids = zip_text_prot(mlm_tokenizer, masked_input_ids, fwd_sequences)
    #pdb.set_trace()
    return ((re_tokenized_fwd_ids.input_ids, re_tokenized_fwd_ids.attention_mask), torch.tensor([torch.sum(i) for i in fwd_scores]), torch.tensor([torch.sum(i) for i in bwd_scores]))
  elif "t5" in config.proposal.model_name.lower():
    window_length = config.proposal.window_length
    max_length, _, _ = sequence_length(inputs, eos_token_id)
    indices = []
    old_token_id = []
    for i in range(batch_size):
      # t5 noising span
      #mask_length = torch.randint(2, 6, (1,))
      if config.proposal.prior == 'pos_weighted':
        assert batch_size == len(priors)

        try:
          if priors[i] is not None:
            resample_index = priors[i].sample()
          else:
            resample_index = max_length[i] - 1
        except:
          #if all else fails, try to append at end 
          resample_index = max_length[i] - 1
        #import pdb; pdb.set_trace()
      else:
        try:
          if max_length[i] == 1:
            resample_index = 0
          else:
            resample_index = torch.randint(1, max_length[i]-window_length, (1,))
        except:
          resample_index = 0
      

      indices.append(resample_index)
      #old_token_id.append(current_input_ids[i][resample_index])
      old_token_id.append(current_input_ids[i][resample_index:resample_index+window_length])
    indices = torch.LongTensor(indices)
    #import pdb; pdb.set_trace()
    #old_token_id = torch.LongTensor(old_token_id)
    #import pdb; pbd.set_trace()
    old_token_id = torch.stack(old_token_id)
    #pdb.set_trace()
     # Create masked version of the inputs
    masked_input_ids = torch.clone(current_input_ids)
    adjusted_masked_input_ids = []
    label_ids = []
    for j in range(masked_input_ids.shape[0]):
      resample_index = indices[j]
      masked_input_ids[j][resample_index] = 32099
      adjusted_masked_input_ids.append(torch.cat([masked_input_ids[j][:resample_index+1], masked_input_ids[j][resample_index+window_length:]])
                                     )
      to_append = [32099]
      for k in old_token_id[j]:
        to_append.append(k.item())
      to_append.append(32098)
      label_ids.append(to_append)
      #label_ids.append([32099, old_token_id[j].item(), 32098])
    label_ids = torch.LongTensor(label_ids)
    masked_input_ids = torch.stack(adjusted_masked_input_ids)
    #pdb.set_trace()
    # Run the masked examples through the language model
    device = model.device
    proposed_state = {
        'input_ids': masked_input_ids.to(device)
        #'attention_mask': inputs['attention_mask']
    }
    revised_attention_mask = (masked_input_ids != 0).to(torch.int64).to(device)
    #import pdb; pdb.set_trace()
    with torch.no_grad():
      #with torch.cuda.amp.autocast(enabled=True):
      if True:
        #mport pdb; pdb.set_trace()
        forward = model.generate(**proposed_state,
                                 do_sample=True,
                                 #top_k=50,
                                 #temperature=1.2,
                                 #top_p=0.92,
                                 #num_beams=1,
                                 output_scores=True,
                                 return_dict_in_generate=True,
                                 max_new_tokens=4,
                                 )
        forward_labels = model.forward(**proposed_state, attention_mask=revised_attention_mask, labels=label_ids.to(device))
        #forward_labels = model.forward(**proposed_state, attention_mask=inputs['attention_mask'], labels=label_ids.to(device))
    #pdb.set_trace()
    fwd_sequences, fwd_scores = t5_post_process(forward)
    bwd_sequences, bwd_scores = t5_post_process_bwd(forward_labels, label_ids)
    
    re_tokenized_fwd_ids = zip_text(mlm_tokenizer, masked_input_ids, fwd_sequences)
    #pdb.set_trace()
    return ((re_tokenized_fwd_ids.input_ids, re_tokenized_fwd_ids.attention_mask), torch.tensor([torch.sum(i) for i in fwd_scores]), torch.tensor([torch.sum(i) for i in bwd_scores]))

  else:
    # Sample positions to resample
    max_length, _, _ = sequence_length_autoregressive(inputs, eos_token_id)
    indices = []
    old_token_id = []
    for i in range(batch_size):
      resample_index = torch.randint(1, max_length[i], (1,))
      indices.append(resample_index)
      old_token_id.append(current_input_ids[i][resample_index])
    indices = torch.LongTensor(indices)
    old_token_id = torch.LongTensor(old_token_id)

    # Run the examples through the language model
    device = model.device
    proposed_state = {
        'input_ids': current_input_ids.to(device),
        'attention_mask': inputs['attention_mask']
    }
    with torch.no_grad():
      with torch.cuda.amp.autocast(enabled=True):
        forward = model(**proposed_state)
    # Gather logits corresponding to the sampled positions-- subtract one to make sure it's output from step before
    logits = vector_gather(forward['logits'], (indices-1).to(forward['logits'].device)).float().cpu()
    # Forward proposal
    forward_logits = logits.clone()
    forward_logits[:, old_token_id] = -float("inf")
    forward_logits[:, exclude_ids] = -float("inf")
    proposal_dist = Categorical(logits=forward_logits)

    # Sample proposed new assignment
    new_token_id = proposal_dist.sample()

    # Backward proposal
    backward_logits = logits.clone()
    backward_logits[:, new_token_id] = -float("inf")
    backward_logits[:, exclude_ids] = -float("inf")
    backward_dist = Categorical(logits=backward_logits)

    # Candidate new sampler state
    proposed_ids = torch.clone(current_input_ids)
    for i in range(batch_size):
      resampled_index = indices[i]
      proposed_ids[i][resampled_index] = new_token_id[i]

    # Evaluate forward and reverse log-probability
    log_prob_new = proposal_dist.log_prob(new_token_id)
    log_prob_old = backward_dist.log_prob(old_token_id)

    return proposed_ids, log_prob_new, log_prob_old


def proposal_func(config, models, log_level=0):
  if config.proposal.method == 'mlm':
    model = models[config.proposal.model_name]['model']
    tokenizer = models[config.proposal.model_name]['tokenizer']
    special_tokens = [tokenizer.mask_token_id, tokenizer.eos_token_id,
                      tokenizer.pad_token_id, tokenizer.bos_token_id]
    if config.proposal.prior == 'pos_weighted':
      tagger = models[config.energy.model_names['pos']]['model']
      tagger_tokenizer = models[config.energy.model_names['pos']]['tokenizer']
    else:
      tagger = None
      tagger_tokenizer = None
    if "prot" in config.proposal.model_name:
      eos = tokenizer.sep_token_id
    else:
      eos = tokenizer.eos_token_id
    def func(state):
      inputs = state.tokens
      #inputs['attention_mask'] = torch.ones_like(inputs['attention_mask'])
      new_token_ids, q_fwd, q_bwd = mlm_proposal(config, inputs.to(model.device), model,
                                                 tokenizer.mask_token_id,
                                                 eos,
                                                 special_tokens,
                                                 log_level=log_level,
                                                 mlm_tokenizer=tokenizer,
                                                 pos_tagger=tagger,
                                                 pos_tokenizer=tagger_tokenizer)
      if isinstance(new_token_ids, tuple):
        new_mask = new_token_ids[1]
        new_token_ids = new_token_ids[0]
      else:
        new_mask = inputs['attention_mask']
      q_fwd = q_fwd.float()
      q_bwd = q_bwd.float()
      #import pdb; pdb.set_trace()
      try:
        new_text = tokenizer.batch_decode(new_token_ids,
                                        skip_special_tokens=True)
        new_tokens = {
          "input_ids": new_token_ids.to(model.device),
          "attention_mask": new_mask.to(model.device)}
      except:
        #this has to be added due to the OPT tokenizer size mismatch
        new_tokens= state.tokens
        new_text=state.text
      
      assert isinstance(new_text, list)
      return State(new_text, tokens=new_tokens), q_fwd, q_bwd

  else:
    raise ValueError(config.proposal.method)
  return func
