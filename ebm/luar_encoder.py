import os
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce, repeat
from einops import rearrange, reduce, repeat
from ml_collections import config_dict
from transformers import AutoModel

TRANFORMER_PATH = #PATH_TO_PRETRAINED_WEIGHTS_HERE

class Transformer(nn.Module):
    """Defines the SBERT model.
    """
    def __init__(self, params):
        super(Transformer, self).__init__()

        self.params = params
        self.create_transformer()
        self.attn_fn = SelfAttention()
        num_features = self.transformer.config.hidden_size
        self.linear = nn.Linear(num_features, self.params.embedding_dim)

  
    def create_transformer(self):
        """Creates the Transformer model.
        """
        transformer_modelnames = {
            "roberta": "paraphrase-distilroberta-base-v1",
            "roberta_base": "roberta-base",
            "chinese_mask": "chinese-bert-wwm-ext",
            "mpnet": "all-mpnet-base-v2",
            "nystromformer_512": "nystromformer-512",
            "multilingual": "multi-qa-mpnet-base-dot-v1",
        }
        modelname = transformer_modelnames[self.params.model_type]

        model_path = os.path.join(TRANFORMER_PATH, modelname)
        self.transformer = AutoModel.from_pretrained(model_path)
      
        
        if self.params.gradient_checkpointing:
            self.transformer.gradient_checkpointing_enable()

        
    def freeze_layers(self, k):
        """Freezes the first `k` Encoder layers closest to the input.

        Args:
            k (int): Number of layers to freeze. 
        """
        indices = range(1, k+1)
        for i in indices:
            for param in self.transformer.encoder.layer[i].parameters():
                param.requires_grad = False
        
    def mean_pooling(self, token_embeddings, attention_mask):
        """Mean Pooling as described in the SBERT paper.
        """
        input_mask_expanded = repeat(attention_mask, 'b l -> b l d', d=768).float()
        sum_embeddings = reduce(token_embeddings * input_mask_expanded, 'b l d -> b d', 'sum')
        sum_mask = torch.clamp(reduce(input_mask_expanded, 'b l d -> b d', 'sum'), min=1e-9)
        return sum_embeddings / sum_mask
    
    def get_episode_embeddings(self, data):
        """Computes the Author Embedding. 
        """
        # batch_size, num_sample_per_author, episode_length
        if self.params.use_topic:
            input_ids, attention_mask, topics = data[0], data[1], data[2]
        else:
            input_ids, attention_mask = data[0], data[1]
            
        B, N, E, _ = input_ids.shape
        
        input_ids = rearrange(input_ids, 'b n e l -> (b n e) l')
        attention_mask = rearrange(attention_mask, 'b n e l -> (b n e) l')
        
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            output_hidden_states=True
        )

        # at this point, we're embedding individual "comments"
        comment_embeddings = self.mean_pooling(outputs['last_hidden_state'], attention_mask)
        comment_embeddings = rearrange(comment_embeddings, '(b n e) l -> (b n) e l', b=B, n=N, e=E)

        # aggregate individual comments embeddings into episode embeddings
        episode_embeddings = self.attn_fn(comment_embeddings, comment_embeddings, comment_embeddings)
        episode_embeddings = reduce(episode_embeddings, 'b e l -> b l', 'max')
        episode_embeddings = self.linear(episode_embeddings)
        
        return episode_embeddings, comment_embeddings
    
    def forward(self, data):
        """Calculates a fixed-length feature vector for a batch of episode samples.

        Args:
        text: A list of lists of lists of texts for a batch of episode samples with shape 
              [num_sample_per_author, episode_length, batch_size].

        Returns:
        A torch.floatTensor of sample features for a batch of episode samples 
        with shape [batch_size, embedding_dim].
        """
        output = self.get_episode_embeddings(data)

        return output


class SelfAttention(nn.Module):
    """Implements Dot-Product Self-Attention as used in "Attention is all You Need".
    """
    def __init__(self):
        super(SelfAttention, self).__init__()

    def forward(self, k, q, v):
        d_k = q.size(-1)
        scores = torch.matmul(k, q.transpose(-2, -1)) / math.sqrt(d_k)
        p_attn = F.softmax(scores, dim=-1)
        
        return torch.matmul(p_attn, v)
    

def create_argument_parser():
    """Defines a parameter parser for all of the arguments of the application.
    """
    cfg = config_dict.ConfigDict()

    cfg.dataset_name = "raw_all"
    cfg.model_type = "roberta"

    cfg.batch_size = 128
    cfg.gradient_checkpointing = False
   
    cfg.episode_length = 16
    cfg.num_sample_per_author = 2
    cfg.embedding_dim = 512
    cfg.use_topic = False 
    return cfg