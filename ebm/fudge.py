import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import reduce, repeat

from ebm.luar_encoder import Transformer
from ebm.luar_encoder import create_argument_parser

class RedditModelMLP:
    """Defines the SBERT model.
    """
    def __init__(self,
                 training_data,
                 val_data,
                 batch_size=32,
                 scale=0.1,
                 sbert_out_size=768,
                 embed_size=512,
                 use_mse=False,
                 learn_scale=True,
                 learning_rate=2e-5,
                 optimizer='adamw'):

        self.create_transformer()
        self.embed_size = embed_size
        self.sbert_out_size = sbert_out_size
        self.training_data = training_data
        self.val_data = val_data
        self.batch_size = batch_size
        self.use_mse = use_mse
        self.learn_scale = learn_scale
        self.learning_rate = learning_rate
        self.optimizer = optimizer
        if self.learn_scale:
          self.linear = nn.Linear(sbert_out_size, embed_size*2)
          self.linear2 = nn.Linear(embed_size*2, embed_size*2)
          self.linear3 = nn.Linear(embed_size*2, embed_size*2)
        else:
          self.linear = nn.Linear(sbert_out_size, embed_size*1)
          self.linear2 = nn.Linear(embed_size*1, embed_size*1)
          self.linear3 = nn.Linear(embed_size*1, embed_size*1)

        self.scale = scale
        
    def create_transformer(self):
        """Creates the transformer model.
        """
        #model_path = os.path.join(transformer_path, "paraphrase-distilroberta-base-v1")
        #model_path = 'roberta-base'
        # model_path = 'distilroberta-base'
        #model_path = 'sentence-transformers/paraphrase-distilroberta-base-v1'
        checkpoint_path = "/exp/rsoto/sbert_mud.pt"
        t = Transformer(create_argument_parser())
        ck = torch.load(checkpoint_path)
        t.load_state_dict(ck)
     
        #self.sbert = AutoModel.from_pretrained(model_path)
        self.sbert = t.transformer
        for param in self.sbert.parameters():
          param.requires_grad = False

    def mean_pooling(self, token_embeddings, attention_mask):
        """Mean Pooling as described in the SBERT paper.
        """
        input_mask_expanded = repeat(attention_mask, 'b l -> b l d', d=self.sbert_out_size).float()
        sum_embeddings = reduce(token_embeddings * input_mask_expanded, 'b l d -> b d', 'sum')
        sum_mask = torch.clamp(reduce(input_mask_expanded, 'b l d -> b d', 'sum'), min=1e-9)
        return sum_embeddings / sum_mask

    def get_author_embedding(self, text):
        """Computes the Author Embedding. 
        """
        input_ids, attention_mask = text[0], text[1]
        
        # input_ids = rearrange(input_ids, 'b n e l -> (b n e) l')
        # attention_mask = rearrange(attention_mask, 'b n e l -> (b n e) l')
        outputs = self.sbert(
            input_ids=input_ids, attention_mask=attention_mask, return_dict=True, output_hidden_states=True)
        
        embedded_episode = self.mean_pooling(outputs['last_hidden_state'], attention_mask)
       
        output1 = F.relu(self.linear(embedded_episode))
        output2 = F.relu(self.linear2(output1))
        author_embedding = self.linear3(output2)

        return author_embedding
    
    
    def forward(self, data):
        """Calculates a fixed-length feature vector for a batch of episode samples.
        """
        output = self.get_author_embedding(data)
        targets = data[2]
        loss = self.mvn_loss(output, targets)
        if not self.use_mse:
          loss = -1 * loss.mean()
        return loss, output
