from absl import logging
import torch
from tqdm import tqdm
import json
from ebm.utils import sequence_length, sequence_length_autoregressive, State, encode_for_mlm
import os
import numpy as np
import copy

def metropolis_hastings_criterion(E_new, E_old, log_Q_fwd, log_Q_rev):
  log_alpha = torch.minimum(torch.zeros(1),
                            E_new + log_Q_rev - E_old - log_Q_fwd).item()
  log_u = torch.log(torch.rand(1)).item()
  if log_u < log_alpha:
    return True
  return False


def batch_mh_trial(E_new, E_old, log_Q_fwd, log_Q_rev):
  #import pdb; pdb.set_trace()
  energy_diff = E_old - E_new

  proposal_ratio = torch.exp(log_Q_rev - log_Q_fwd)
  alpha = torch.minimum(torch.exp(energy_diff) * proposal_ratio,
                        torch.ones_like(energy_diff))

  alpha = torch.nan_to_num(alpha)
  return torch.bernoulli(alpha)


def metropolis_hastings(initial_state, energy_func, proposal_func,
                        full_config, idx, eos_token_id, tokenizer, log_level=0,
                        save_interval=50, output_file=None, uniform_sampling=False):

  config = full_config.sampler
  if full_config.proposal.model_name in ['roberta-base'] or 't5' in full_config.proposal.model_name:
    _, max_length, _ = sequence_length(initial_state.tokens, eos_token_id)
  else:
    _, max_length, _ = sequence_length_autoregressive(initial_state.tokens, eos_token_id)
  n_accept = 0
  state = copy.deepcopy(initial_state)
  i_text = copy.deepcopy(initial_state).text
  states = []
  disable = log_level < 1
  utilization = -1
  batch_size = len(i_text) if isinstance(i_text, list) else len(i_text.text)
  for i in (pbar := tqdm(range(1, config.num_epochs*max_length + 1), disable=disable)):
    if log_level > 2:
      logging.info("[step %i] Current state: %s", i, state)
      logging.info("GPU Utilization: %i", torch.cuda.utilization())
    
    if uniform_sampling:
      assert isinstance(state.text, list)
      s_idx = np.random.randint(0, high=len(state.text[0]), size=(batch_size,), dtype=int)
      context = []
      for si, s in enumerate(s_idx):
        context.append([state.text[si][:s], state.text[si][s+1:]])
      
      temp_texts = []
      initial_temp_texts = []
      for st in range(len(state.text)):
        temp_texts.append(state.text[st][s_idx[st]])
        initial_temp_texts.append(initial_state.text[st][s_idx[st]])
      temp_tokens = encode_for_mlm(temp_texts, tokenizer)
      initial_temp_tokens = encode_for_mlm(initial_temp_texts, tokenizer)

      temp_state = State(temp_texts, tokens=temp_tokens)
      temp_initial_state = State(initial_temp_texts, tokens=initial_temp_tokens)
    else:
      context = None
      temp_state = state
      temp_initial_state = initial_state
    energy_old = energy_func(temp_state, context=context, initial_state=temp_initial_state)
    if i % save_interval == 0 and i > config.burn_in:

      json_obj = {'initial': i_text,
                  f'step_{i}': state.text,
                  'idx': idx,
                  'energy': energy_old.tolist() }
      output_file.write(json.dumps(json_obj) + '\n')
      output_file.flush()
      os.fsync(output_file.fileno())  # overkill, maybe too slow
    new_state, log_q_fwd, log_q_rev = proposal_func(temp_state)
    if log_level > 2:
      logging.info("[step %i] Proposed state: %s", i, new_state)
    energy_new = energy_func(new_state, context=context, initial_state=temp_initial_state)

    if log_level > 4:
      logging.info("[step %i] energy_new: %f energy_old: %f q_new: %f, q_old: %f",
                   i, energy_new, energy_old, torch.exp(log_q_fwd),
                   torch.exp(log_q_rev))
    trial = batch_mh_trial(energy_new, energy_old, log_q_fwd,
                           log_q_rev)
    batch_size = trial.shape[0]
    accepted = 0
    same = 0
    for j in range(batch_size):
      accept = trial[j]
      if accept:
        if log_level > 3:
          logging.info("[step %i] Accepted proposal", i)
        
        # need to update for sampling setup
        if uniform_sampling:
          # pick out the new state, should add this to State object instead
          sampled_index = s_idx[j]
          state.text[j][sampled_index] = new_state.text[j]
          
          # we need to carefully update tokens due to padding issues
          #i mport pdb; pdb.set_trace()
          # if state.tokens[j]['input_ids'][sampled_index].shape[0] <= new_state.tokens['input_ids'][j].shape[0]:
          #   state.tokens[j]['input_ids'][sampled_index] = new_state.tokens['input_ids'][j][:state.tokens[j]['input_ids'][sampled_index].shape[0]]
          #   state.tokens[j]['attention_mask'][sampled_index] = new_state.tokens['attention_mask'][j][:state.tokens[j]['attention_mask'][sampled_index].shape[0]]
          # else:
          #   state.tokens[j]['input_ids'][sampled_index] = torch.nn.functional.pad(new_state.tokens['input_ids'][j], (0, state.tokens[j]['input_ids'][sampled_index].shape[0] - new_state.tokens['input_ids'][j].shape[0]), mode='constant', value=tokenizer.pad_token_id)
          #   state.tokens[j]['attention_mask'][sampled_index] = torch.nn.functional.pad(new_state.tokens['attention_mask'][j], (0, state.tokens[j]['attention_mask'][sampled_index].shape[0] - new_state.tokens['attention_mask'][j].shape[0]), mode='constant', value=0)
          state.tokens = encode_for_mlm(state.text, tokenizer)
          #state.tokens = [ii.to(device="cuda") for ii in state.tokens]
          n_accept += 1
        else:
          if new_state.text[j]!=state.text[j]:
            state.accept(j, new_state, tokenizer)
            n_accept += 1
      else:
        if log_level > 3:
          logging.info("[step %i] Rejected proposal", i)
      accept_rate = n_accept / (i * batch_size)
    if i % 10 == 0:
      utilization = torch.cuda.utilization()
    pbar.set_description(f"Acceptance rate: {accept_rate:.3f}  GPU util: {utilization}")
    if i > config.burn_in:
      states.append(copy.deepcopy(state))
  return states

def breadth_first_metropolis_hastings(
  batch, 
  energy_func, 
  proposal_func,
  full_config,  
  tokenizer, 
  log_level=0,
  uniform_sampling=False
):

  config = full_config.sampler
  n_accept = 0
  disable = log_level < 1
  utilization = -1

  # TODO: currently this will only work for the 'coding' task
  # can't the old energy be cached?
  energy_old = energy_func(
    batch, 
    context=None, 
    initial_state=None, 
    use_cached_energy=True
  )
  proposed_batch, log_q_fwd, log_q_rev = proposal_func(batch)
  energy_new = energy_func(
    proposed_batch, 
    context=None, 
    initial_state=None,
    use_cached_energy=False
  )


  ## Logging
  if log_level > 2:   
    for i, example in enumerate(batch.nodelist):
      logging.info("#" * 80)
      logging.info(f"number of tries: {example.tries}")
      logging.info(f"Old state (energy: {example.energy}):")
      logging.info(f"\n{example}")
      logging.info(f"Proposed state (energy: {energy_new[i]}):")
      logging.info(f"\n{example.instance['proposal']}")
      logging.info("#" * 80)
    logging.info(
      f"q_new: {torch.exp(log_q_fwd)}  q_old: {torch.exp(log_q_rev)}")
    logging.info("GPU Utilization: %i", torch.cuda.utilization())
  ## 

  # accept/reject new states
  trial = batch_mh_trial(energy_new, energy_old, log_q_fwd, log_q_rev)
  batch_size = trial.shape[0]
  new_batch = []
  accepted = 0
  for j in range(batch_size):
    accept = trial[j]
    if accept:
      accepted += 1
      if log_level > 3:
        logging.info(f"Accepted proposal {j}")
      new_batch.append(proposed_batch.nodelist[j])
    else:
      if log_level > 3:
        logging.info(f"Rejected proposal {j}")
      new_batch.append(batch.nodelist[j])
#  if i % 10 == 0:
#    utilization = torch.cuda.utilization()
  
  return {"batch": new_batch, "num_accepted": accepted}

def simple_sample(
  batch, 
  energy_func, 
  proposal_func,
  full_config,  
  tokenizer, 
  log_level=0,
  uniform_sampling=False
):
  config = full_config.sampler
  n_accept = 0
  disable = log_level < 1
  utilization = -1

  # TODO: currently this will only work for the 'coding' task
  # can't the old energy be cached?
  proposed_batch, log_q_fwd, log_q_rev = proposal_func(batch)
  energy_new = energy_func(proposed_batch, context=None, initial_state=None)


  ## Logging
  if log_level > 2:   
    for i, example in enumerate(batch.nodelist):
      logging.info("#" * 80)
      logging.info(f"number of tries: {example.tries}")
      logging.info(f"Old state (energy: {example.energy}):")
      logging.info(f"\n{example}")
      logging.info(f"Proposed state (energy: {energy_new[i]}):")
      logging.info(f"\n{example.instance['proposal']}")
      logging.info("#" * 80)
    logging.info(
      f"q_new: {torch.exp(log_q_fwd)}  q_old: {torch.exp(log_q_rev)}")
    logging.info("GPU Utilization: %i", torch.cuda.utilization())
  ## 


  accepted += 1
  if log_level > 3:
    logging.info(f"Accepted proposal {j}")
  new_batch.append(proposed_batch.nodelist[j])
  
  return {"batch": new_batch, "num_accepted": accepted}

def run_gwg():
  pass
