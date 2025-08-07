from absl import logging
import einops
import torch
from transformers import AutoModelForMaskedLM, AutoModel, AutoTokenizer, AutoModelForCausalLM, T5ForConditionalGeneration
from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification, AutoConfig, AlbertTokenizer
from bert_score.scorer import BERTScorer
from ebm.style_scorer import StyleScorer
import torch.nn.functional as F
import warnings
import copy
from collections import deque
import warnings
import json
#from ctrl.conditioning_model.model_v0 import RedditModelMLP


def normalized_document_embedding(model, tokenizer, text):
  # Tokenize sentences
  encoded_input = tokenizer(text, padding=True, truncation=True,
                            return_tensors='pt').to("cuda")

  # Compute token embeddings
  with torch.no_grad():
    model_output = model(**encoded_input)
  # Perform pooling
  embeddings = mean_pooling(model_output, encoded_input['attention_mask'])

  # Return normalized embedding
  return F.normalize(embeddings, p=2, dim=1)


def mean_pooling(model_output, attention_mask):
  token_embeddings = model_output[0]
  input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
  return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)


def vector_gather(vectors, indices):
  """
  Gathers (batched) vectors according to indices.
  Arguments:
        vectors: Tensor[N, L, D]
        indices: Tensor[N, K] or Tensor[N]
  Returns:
        Tensor[N, K, D] or Tensor[N, D]
  """
  N, L, D = vectors.shape
  squeeze = False
  if indices.ndim == 1:
    squeeze = True
    indices = indices.unsqueeze(-1)
  N2, K = indices.shape
  assert N == N2
  indices = einops.repeat(indices, "N K -> N K D", D=D)
  out = torch.gather(vectors, dim=1, index=indices)
  if squeeze:
    out = out.squeeze(1)
  return out


def sequence_length(X, eos_token_id):
  if isinstance(X, list):
    eq_eos = [ii['input_ids'] == eos_token_id for ii in X]
    return None, max([max(ii.nonzero()[:, 1] - 1).item() for ii in eq_eos]), None
  else:
    eq_eos = X['input_ids'] == eos_token_id
  return (eq_eos.nonzero()[:, 1] - 1,
          max(eq_eos.nonzero()[:, 1] - 1).item(),
          torch.argmax(eq_eos.nonzero()[:, 1] - 1).cpu().item())


def sequence_length_autoregressive(X, eos_token_id):
  lengths = X['attention_mask'].sum(dim=1)
  return(lengths,
        max(lengths).item(),
        torch.argmax(lengths).cpu().item())


def batched_index_select(input_, dim, index):
  for ii in range(1, len(input_[0].shape)):
    if ii != dim:
      index = index.unsqueeze(ii)
  expanse = list(input_.shape[1:])
  expanse[0] = -1
  expanse[dim] = -1
  index = index.expand(expanse).unsqueeze(0)
  index = index.repeat(input_.shape[0], 1, 1, 1)
  return torch.gather(input_, dim + 1, index)


def encode_for_mlm(text, tokenizer):
  if isinstance(text[0], list):
    return [tokenizer(i, add_special_tokens=True, truncation=True,
                   padding="longest", return_attention_mask=True,
                   return_tensors="pt", max_length=512) for i in text]
  else:
    return tokenizer(text, add_special_tokens=True, truncation=True,
                    padding="longest", return_attention_mask=True,
                    return_tensors="pt", max_length=512)


def load_models(config, compile_graph=False):
  if compile_graph:
    torch.set_float32_matmul_precision('high')
  
  if torch.cuda.is_available():
    device_id = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(device_id)
    logging.info("Using GPU %i (%s)", device_id, device_name)
  else:
    logging.info("Using CPU")
  models = dict()
  model_names = [config.proposal.model_name]
  for k, v in config.energy.model_names.items():
    if k not in ['bert-score', 'hamming', 'style']:
      model_names.append(v)
  device = "cuda:0" if torch.cuda.is_available() else "cpu"
  for model_name in set(model_names):
    logging.info("Loading %s", model_name)
    if model_name in ['roberta-base', 'roberta-large',
                      'microsoft/deberta-v3-base','DeepChem/ChemBERTa-77M-MLM' ]:
      model = AutoModelForMaskedLM.from_pretrained(model_name)
    elif config.proposal.method == 'code-infill':
      model = CausalLM(
        model_name=model_name,
        tokenizer_name=model_name,
        model_config=config.llm.model_config,
        generation_config=config.llm.generation_config,
      )
      model.tokenizer.pad_token = model.tokenizer.eos_token
    elif 'fudge' in model_name:
      checkpoint = torch.load(model_name)
      #model = RedditModelMLP('', '', embed_size=512, learn_scale=True, use_mse=False)
      raise NotImplementedError
      model.load_state_dict(checkpoint['state_dict'], strict=False)

    elif 'cardiffnlp' in model_name:
      model = AutoModelForSequenceClassification.from_pretrained(model_name)
    elif 'pos' in model_name:
      model = AutoModelForTokenClassification.from_pretrained(model_name)
    elif 'sentence-transformers' in model_name:
      model = AutoModel.from_pretrained(model_name)
    elif model_name in ['gpt2-large', 'facebook/opt-1.3b', 'facebook/opt-350m', 'facebook/opt-125m']:
      model = AutoModelForCausalLM.from_pretrained(model_name)
    elif 't5' in model_name.lower():
      model = T5ForConditionalGeneration.from_pretrained(model_name)
    elif 'ace2' in model_name.lower() or "trained_yelp_scorer" in model_name.lower() or "proxy" in model_name.lower():
      model = AutoModelForSequenceClassification.from_pretrained(model_name, from_tf=False)

    else:
      raise ValueError(model_name)

    # Set to eval mode
    if "incoder" not in model_name.lower() and config.proposal.method != 'code-infill':
      model.eval()
    
      # Move model to device
      model = model.to(device)

    # [Optional] HuggingFace-specific optimizations
    #model = model.to_bettertransformer()
    
    # [Optional] Compile
    if compile_graph:
      model = torch.compile(model)
    if model_name in ['gpt2-large', 'facebook/opt-350m', 'facebook/opt-125m', 'facebook/opt-1.3b'] or 't5' in model_name.lower():
      if "prot" in model_name.lower():
        tok = AlbertTokenizer.from_pretrained("Rostlab/prot_t5_xl_uniref50")
      else:
        tok = AutoTokenizer.from_pretrained(model_name)
      if tok.pad_token_id==None:
        print("resizing")
        tok.add_special_tokens({'pad_token': '[PAD]'})
        model.resize_token_embeddings(len(tok))
      models[model_name] = {'model': model,
                            'tokenizer': tok}
    elif config.proposal.method == 'code-infill':
      tok = model.tokenizer
      models[model_name] = {
        'model': model,
        'tokenizer': tok
      }
    elif 'pos' in model_name:
      tok = AutoTokenizer.from_pretrained(model_name)
      models[model_name] = {'model': model,
                            'tokenizer': tok}
    elif 'fudge' in model_name:
      models['fudge'] = {'model': model,
                            'tokenizer': AutoTokenizer.from_pretrained(
                                'roberta-base')
      }

    elif model_name != 'microsoft/deberta-v3-base':
      models[model_name] = {'model': model,
                            'tokenizer': AutoTokenizer.from_pretrained(
                                model_name)
      }
    else:  # special case: this deberta-v3 model uses another tokenizer
      models[model_name] = {'model': model,
                            'tokenizer': AutoTokenizer.from_pretrained(
                                'microsoft/deberta-base')
      }
  expert_models = dict()
  for expert, model_name in config.energy.model_names.items():
    if expert == 'bert-score':
      model = BERTScorer(model_name, device=device, use_fast_tokenizer=True)
      expert_models[expert] = model
    elif expert == 'hamming':
      continue  # no associated model
    elif expert == 'style':
      model = StyleScorer(model_name, device=device,
                          compile_graph=compile_graph)
      expert_models[expert] = model
    elif expert == 'fudge':
      expert_models[expert] = models['fudge']
    else:  # e.g., sbert
      expert_models[expert] = models[model_name]

  return models, expert_models


class State:
  """Ultimately, this should support tokenization caching and batching.
  For now, it's a thin wrapper around a list of strings.

  """
  
  def __init__(self, text, tokens=None, instances=None):
    """
    instance: includes additional fields from the dataset that `text` appears in
    such as the prompt or test cases
    """
    if not isinstance(text, list):
      raise ValueError(f"Expected list, got {type(text)}")
    self.text = text
    self.tokens = tokens
    #self.instances = instances

  def accept(self, i, new_state, tokenizer):
    self.text[i] = new_state.text[i]
    self.tokens= encode_for_mlm(self.text, tokenizer)

  def __str__(self):
    return str(self.text)

