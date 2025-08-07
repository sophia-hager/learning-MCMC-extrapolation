import torch
import numpy as np
from torch.nn.functional import log_softmax
from functools import partial
from ebm.utils import sequence_length
from ebm.utils import batched_index_select
from ebm.utils import normalized_document_embedding
from ebm.utils import encode_for_mlm
from transformers import AutoTokenizer
import torch
import torch.nn.functional as F
import math
from torch.distributions.multivariate_normal import MultivariateNormal
from time import time

from ebm.code_ebm.code_energy import (
  default_code_energy, 
  test_case_energy,
  many_test_cases_energy
)

def compute_raw_mlm_energy(inputs, model, eos_token_id, mask_token_id):
  """ This corresponds to E_raw in https://arxiv.org/pdf/2106.02736.pdf

  """
  input_ids = inputs['input_ids']
  attention_mask = inputs['attention_mask']
  device = input_ids.device
  max_length = inputs['attention_mask'].shape[1]
  # Sequence length (excluding BOS/EOS)
  lengths = attention_mask.sum(axis=1)-2
  T = max(attention_mask.sum(axis=1)-2).item()
  long_ind = torch.argmax(lengths).item()
  
  # Create the batch of modified inputs where the batch size
  # is the number of non-terminal positions in the input.
  # Note: `repeat' copies the tensor’s data.
  batch_input_ids = input_ids.unsqueeze(1).repeat(1, T, 1)
  batch_attention_mask = attention_mask.unsqueeze(1).repeat(1, T, 1)
  batch_size = input_ids.shape[0]
  mask_pos = torch.zeros(T).long()
  mask_ids = torch.zeros(input_ids.shape[0], T).long()

  for b in range(T):
    # t indexes the batch, pos is the position
    pos = b + 1
    mask_pos[b] = pos
    # Symbol at position t
    mask_ids[:,b] = input_ids[:, pos]

    # Mask position t
    batch_input_ids[:, b, pos] = mask_token_id
  batch_input_ids = batch_input_ids.reshape(T * batch_size, -1)
  batch_attention_mask = batch_attention_mask.reshape(T * batch_size, -1)

  X_new = {
      'input_ids': batch_input_ids.to(device),
      'attention_mask': batch_attention_mask.to(device)
  }
  if "t5" in str(type(model)):
    
    temp = torch.flatten(mask_ids).unsqueeze(1)
    labels = torch.hstack([torch.zeros_like(temp), temp, torch.ones_like(temp)])
    # Batch forward pass to compute raw logits for each position T
    with torch.no_grad():
      with torch.cuda.amp.autocast(enabled=True):
        forward = model(**X_new, labels=labels.to(device))
      logits = forward['logits']  # (T, max_len, vocab_size)
      logits = logits.reshape(batch_size, T, -1)
  else:
    # Batch forward pass to compute raw logits for each position T
    with torch.no_grad():
      with torch.cuda.amp.autocast(enabled=True):
        forward = model(**X_new)
      logits = forward['logits']  # (T, max_len, vocab_size)
      logits = logits.reshape(batch_size, T, max_length, -1)

    # For each batch element t, extract the position-specific potential
    # at t + 1 corresponding to masked_input_ids[t]

    # Step 1: Select the masked positions
    logits = batched_index_select(logits, 1, mask_pos.unsqueeze(1).to(logits.device)).squeeze(2)

  # Step 2: Gather the logit values for the masked ids by sentence in
  # the batch.
  logits = torch.index_select(logits, -1, mask_ids.flatten().to(device))
  ind = torch.ones(batch_size).unsqueeze(1).repeat(1,T).unsqueeze(2).to(dtype=torch.int64)*long_ind
  logits = torch.gather(logits, 2, ind.to(logits.device)).cpu().float()
  out = []

  # Sum per batch, excluding the necessary indices for if a sentence
  # is shorter than the longest sentence.
  for i in range(0, lengths.shape[0]):
    out.append(logits[i, :lengths[i]].sum())
  return - torch.tensor(out)


def mlm_energy(state, model, tokenizer, molecule=False):
  mask_token = tokenizer.mask_token
  mask_token_id = tokenizer.encode(mask_token)[1]
  if "t5" in str(type(model)) or molecule==True:
    eos_token_id = tokenizer.sep_token_id
  else:
    eos_token_id = tokenizer.eos_token_id
  inputs = {}
  inputs["input_ids"] = state.tokens["input_ids"].to(model.device)
  inputs["attention_mask"] = state.tokens["attention_mask"].to(model.device)

  energy = compute_raw_mlm_energy(inputs, model, eos_token_id,
                                  mask_token_id)
  if molecule == True:
    energy+=count_brackets(state, model)
  return energy

def count_brackets(state, model):
  scores = []
  for i in state.text:
    score = 0
    if i.count("(")!= i.count(")") or i.count("[")!=i.count("]"):
      score=100000
    scores.append(score)
  return torch.tensor(scores)

def fudge_energy_autoregressive(state,
                                model,
                                conditioning_model,
                                tokenizer,
                                conditioning_tokenizer, 
                                reference_embedding, alpha=1.0):
  with torch.no_grad():
    inputs = encode_for_mlm(state.text, tokenizer)
    logits = model.forward(input_ids=inputs['input_ids'].to("cuda:0"), attention_mask=(inputs['attention_mask']).to("cuda:0")).logits.cpu()
    logits = logits[..., :-1, :].contiguous()
    scores = (logits.gather(2, inputs['input_ids'][:, 1:].unsqueeze(2)).squeeze() - logits.logsumexp(2))*inputs["attention_mask"][:,1:]
    #import pdb; pdb.set_trace()
    # batched version
    input_sequence = inputs['input_ids']
    input_mask = inputs['attention_mask']
    input_sequence[:, 0] = torch.zeros_like(input_sequence[:, 0])
    fudged_scores = []

    for j in range(1, input_sequence.shape[1]):
        batch_inputs= [input_sequence[:, :j].to('cuda'), input_mask[:, :j].to('cuda')]
        output = conditioning_model.get_author_embedding(batch_inputs)
        dim = int(output.shape[1]/2)
        output_locs = output[:, :dim]
        scales = output[:, dim:]
        scales = torch.nn.functional.softplus(scales)
        scales = torch.diag_embed(scales)
        scales = scales.to(output.device)
        dist = MultivariateNormal(output_locs, scales)
        fudged_scores.append(dist.log_prob(torch.tensor(reference_embedding).to('cuda')).detach().cpu().reshape((-1,1)))
    all_fudge = torch.hstack(fudged_scores)
    score_tensor = all_fudge * inputs["attention_mask"][:,1:]
    # import pdb; pdb.set_trace()
    #sc = alpha*scores + -1*(1-alpha)*score_tensor
    sc = alpha*scores + (1-alpha)*score_tensor
    return sc.mean(dim=1) * -1


def mlm_energy_autoregressive(state, model, tokenizer):
  with torch.no_grad():
    inputs = encode_for_mlm(state.text, tokenizer)
    logits = model.forward(input_ids=inputs['input_ids'].to("cuda:0"), attention_mask=(inputs['attention_mask']).to("cuda:0")).logits.cpu()
    logits = logits[..., :-1, :].contiguous()
    #import pdb; pdb.set_trace()
    scores = (logits.gather(2, inputs['input_ids'][:, 1:].unsqueeze(2)).squeeze()- logits.logsumexp(2))*inputs["attention_mask"][:,1:]
    #energy = scores.sum(dim=1)*-1 
    energy = scores.mean(dim=1)*-1
  #import pdb; pdb.set_trace()
  return energy

def disc_energy(state, model, tokenizer, target_class):
  inputs = tokenizer(state.text, return_tensors='pt', truncation=True,
                     padding=True)
  inputs = inputs.to(model.device)
  with torch.no_grad():
    output = model(**inputs)
    scores = log_softmax(output[0][0], dim=-1).cpu()
    energy = - scores[target_class]
  return energy


def hamming_energy(current_state, reference_state=None,
                   tokenizer=None):
  
  vocab_size = len(tokenizer)
  inputs_all = tokenizer(current_state.text + reference_state.text, return_tensors='pt', add_special_tokens=True,
                         truncation=True, padding='longest', max_length=512)
  inputs0 = inputs_all['input_ids'][:len(current_state.text)]
  inputs1 = inputs_all['input_ids'][len(current_state.text):]
  # inputs0 = current_state.tokens
  # inputs1 = reference_state.tokens
  try:
    #import pdb; pdb.set_trace()
    return np.sum(1 - np.array((inputs0.cpu() == inputs1.cpu()).numpy()), axis=-1)
  except:
    #import pdb; pdb.set_trace()
    print(current_state.tokens['input_ids'].shape)
    print(reference_state.tokens['input_ids'].shape)
    raise ValueError
    
def regression_energy( state, model, tokenizer=None, negate=1):
  inputs = tokenizer(state.text, return_tensors='pt', truncation=True,
                     padding=True, max_length=512)
  inputs = inputs.to(model.device)
  with torch.no_grad():
    output = model(**inputs)
  return output["logits"].cpu().squeeze()*negate


def bert_score_energy(current_state, reference_state=None, scorer=None):
  metrics = scorer.score(current_state.text, reference_state.text)
  return - metrics[2]  # returns precision, recall, and F1


def sbert_energy(current_state, reference_state=None,
                 model=None, tokenizer=None):
  current_embeddings = normalized_document_embedding(model, tokenizer,
                                                     current_state.text)
  reference_embeddings = normalized_document_embedding(model,
                                                       tokenizer,
                                                       reference_state.text)
  cos_sim = F.cosine_similarity(current_embeddings,
                                reference_embeddings, dim=1, eps=1e-8)
  sim = 1. - torch.arccos(cos_sim - 1e-5) / math.pi  # bigger is better
  energy = - sim.to('cpu')
  #import pdb; pdb.set_trace()
  return energy
  

def style_energy(current_state, reference_state=None, model=None):
  score = model.score(current_state, reference_state)
  #import pdb; pdb.set_trace()
  return score


def energy_func(config, models, reference_state=None, reference_embedding=None,
                episode_context=None, uniform_sample=False, alpha=1.0):
  
  #def variable_product_of_experts(state, context):
  fs = []
  if 'fudge' in config.energy.experts:
    ws = config.energy.weights[:-1]
  else:
    ws = config.energy.weights
  logged_experts = []
  for expert, weight in zip(config.energy.experts, config.energy.weights):
    if expert == 'mlm-raw' and config.energy.model_names['mlm-raw'] in ['roberta-base', 'roberta-large',
                      'microsoft/deberta-v3-base', 'Rostlab/prot_t5_xl_uniref50']:
      fs.append(partial(mlm_energy, model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer']))
    elif expert== 'mlm-raw' and config.energy.model_names['mlm-raw'] in ['DeepChem/ChemBERTa-77M-MLM']:
      fs.append(partial(mlm_energy, model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer'], molecule=True))
    elif expert == 'mlm-raw' and 'fudge' in config.energy.experts:
      fs.append(partial(fudge_energy_autoregressive, model=models[expert]['model'],
                        conditioning_model=models['fudge']['model'],
                        tokenizer=models[expert]['tokenizer'],
                        conditioning_tokenizer=models['fudge']['tokenizer'],
                        reference_embedding=reference_embedding, alpha=alpha))
    elif expert == 'mlm-raw':
      fs.append(partial(mlm_energy_autoregressive, model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer']))
    elif expert == 'code':
      fs.append(partial(
        default_code_energy,
        causallm=models[expert]['model'],
        completion_token_id=config.completion_token_id,
        conditional=config.energy.conditional,
        runtime_feedback=config.energy.runtime_feedback,
        timeout=config.energy.sandbox_timeout,
        sandbox_endpoint=config.energy.sandbox_endpoint,
      ))
    elif expert == 'unit-tests':
      fs.append(partial(
        many_test_cases_energy,
        timeout=config.energy.sandbox_timeout,
        sandbox_endpoint=config.energy.sandbox_endpoint,
      ))
    elif expert == 'discriminative':
      model_name = config.energy.model_names[expert]
      fs.append(partial(disc_energy,
                        model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer'],
                        target_class=config.energy.target_class[model_name]))
    elif expert == "stability":
      model_name = config.energy.model_names[expert]
      fs.append(partial(regression_energy,
                        model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer']))
    elif expert == "sentiment":
      model_name = config.energy.model_names[expert]
      if config.energy.direction==1:
        negate = -1
      else:
        negate = 1
      fs.append(partial(regression_energy,
                        model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer'],
                        negate=negate))
    elif expert == "molecule":
      model_name = config.energy.model_names[expert]
      fs.append(partial(regression_energy,
                        model=models[expert]['model'],
                        tokenizer=models[expert]['tokenizer'],
                        negate=-1))
    elif expert == 'bert-score':
      scorer = models[expert]
      fs.append(partial(bert_score_energy,
                        reference_state=reference_state, scorer=scorer))
    elif expert == 'sbert':
      model = models[expert]['model']
      tokenizer = models[expert]['tokenizer']
      if uniform_sample:
        fs.append(partial(sbert_energy, model=model, tokenizer=tokenizer))
      else:
        fs.append(partial(sbert_energy,
                        reference_state=reference_state, model=model,
                        tokenizer=tokenizer))
    elif expert == 'hamming':
      tokenizer_type = config.energy.model_names[expert]
      tokenizer = AutoTokenizer.from_pretrained(tokenizer_type)
      if config.proposal.method == "code-infill":
        tokenizer = models['code']['model'].tokenizer # CausalLM has-a tokenizer
      if uniform_sample:
        fs.append(partial(hamming_energy,
                          tokenizer=tokenizer))
      else:
        fs.append(partial(hamming_energy,
                          reference_state=reference_state,
                          tokenizer=tokenizer))
    elif expert == 'style':
      model = models[expert]
        # TODO: make sure setting attributes like this is safe
      model.reference_embeddings = torch.tensor(reference_embedding).to(model.device)
      if uniform_sample:
        fs.append(partial(style_energy))
      else:
        model.episode_context = episode_context
        fs.append(partial(style_energy,
                          reference_state=reference_state,
                          model=model))
    elif expert == 'fudge':
      # already handled in MLM
      pass
    else:
      raise ValueError(expert)
    if expert != 'fudge':
      logged_experts.append(expert)


  def product_of_experts(
    state,
    context=None,
    initial_state=None,
    use_cached_energy=False,
  ):
  
    assert len(fs) == len(ws)
    assert len(logged_experts) == len(fs)
    if uniform_sample:
      assert context
      assert initial_state
      energy_sum = 0
      for idx, e in enumerate(logged_experts):
        if e == 'sbert' or e == 'hamming':
          energy_sum += ws[idx] * fs[idx](state, reference_state=initial_state)
        elif e == 'style':
          model = models['style']
          model.episode_context = context
          energy_sum += ws[idx] * fs[idx](state, reference_state=initial_state, model=model)
        else:
          energy_sum += ws[idx] * fs[idx](state)
      return energy_sum
    else:
      if config.proposal.method == 'code-infill':
        # use cached energies if allowed and available
        if state.has_cached_energies and use_cached_energy:
          return state.cached_energies
        
        energy_sum = sum([w * f(state) for f, w in zip(fs, ws)])
        for i, node in enumerate(state.nodelist): # logging
          node.energy = energy_sum[i]
        return energy_sum
      else:
        return sum([w * f(state) for f, w in zip(fs, ws)])

  return product_of_experts
