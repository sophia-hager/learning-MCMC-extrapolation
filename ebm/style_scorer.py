from ebm.luar_encoder import Transformer
from ebm.luar_encoder import create_argument_parser
from transformers import AutoTokenizer, AutoModel
import torch
import math
import torch.nn.functional as F
from einops import rearrange

class StyleScorer:
    def __init__(self, model_name, device, compile_graph=False):
        self.model_name = model_name
        self.device = device
        if model_name=='AnnaWegmann/Style-Embedding':
            self.model = AutoModel.from_pretrained(model_name).to(device)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        elif '.ckpt' in model_name:
            params = create_argument_parser()
            params.embedding_dim = 1024
            self.model = Transformer(params).to(device)
            self.model.load_state_dict(torch.load(model_name)['state_dict'])
            self.model.eval()
            if compile_graph:
              self.model = torch.compile(self.model)
            self.tokenizer = AutoTokenizer.from_pretrained('roberta-base')
        elif '.pt' in model_name:
            params = create_argument_parser()
            params.embedding_dim = 512
            self.model = Transformer(params).to(device)
            self.model.load_state_dict(torch.load(model_name), strict=False)
            self.model.eval()
            if compile_graph:
              self.model = torch.compile(self.model)
            self.tokenizer = AutoTokenizer.from_pretrained('roberta-base')
        self.reference_embeddings = None
        self.episode_context = None
        
    def mean_pooling(self,model_output, attention_mask):
        token_embeddings = model_output[0] #First element of model_output contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    def get_embeddings(self, encoded_input):
        if self.model_name == "AnnaWegmann/Style-Embedding":
            with torch.no_grad():
                model_output = self.model(**encoded_input)
            return self.mean_pooling(model_output, encoded_input['attention_mask'])
        elif '.ckpt' in self.model_name or '.pt' in self.model_name:
            with torch.no_grad():
                batch_ids=torch.unsqueeze(torch.unsqueeze(encoded_input['input_ids'], 1),1)
                batch_mask=torch.unsqueeze(torch.unsqueeze(encoded_input['attention_mask'], 1),1)
                with torch.cuda.amp.autocast(enabled=True):
                  model_output = self.model.forward((batch_ids,batch_mask))
            return torch.nn.functional.normalize(model_output[0].float(), dim=-1)
        else:
            raise ValueError
    
    def score(self, current_state, reference_state):
        if self.episode_context is not None:
            texts_in_context = []
            for batch_index, text in enumerate(current_state.text):
                left_context = self.episode_context[batch_index][0]
                right_context = self.episode_context[batch_index][1]
                texts_in_context.extend(left_context)
                texts_in_context.append(text)
                texts_in_context.extend(right_context)
            batch_size = len(current_state.text)
            episode_length = len(self.episode_context[0][0]) + len(self.episode_context[0][1]) + 1
            encoded_input_curr = self.tokenizer(texts_in_context, padding=True, truncation=True, return_tensors='pt').to(self.device)
            if self.model_name == "AnnaWegmann/Style-Embedding":
              raise NotImplementedError
            elif '.ckpt' in self.model_name or '.pt' in self.model_name:
              with torch.no_grad():
                ids = rearrange(encoded_input_curr['input_ids'], '(b e) l -> b e l', b=batch_size, e=episode_length)
                mask = rearrange(encoded_input_curr['attention_mask'], '(b e) l -> b e l', b=batch_size, e=episode_length)
                model_output = self.model.forward((ids.unsqueeze(1), mask.unsqueeze(1)))
                sentence_embeddings_curr = model_output[0]
            else:
                raise ValueError
        else:
            encoded_input_curr = self.tokenizer(current_state.text, padding=True, truncation=True, return_tensors='pt').to(self.device)
            sentence_embeddings_curr = self.get_embeddings(encoded_input_curr)

        if self.reference_embeddings is None:
            encoded_input_ref = self.tokenizer(reference_state.text, padding=True, truncation=True, return_tensors='pt').to(self.device)
            sentence_embeddings_ref = self.get_embeddings(encoded_input_ref)
            self.reference_embeddings = sentence_embeddings_ref
        
        #dist = ((sentence_embeddings_curr*self.reference_embeddings).sum(1))
        cos_sim = F.cosine_similarity(sentence_embeddings_curr, self.reference_embeddings, dim=1, eps=1e-8)
        sim = 1. - torch.arccos(cos_sim) / math.pi  # bigger is better
        return - sim.to('cpu')

