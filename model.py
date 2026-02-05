import torch
import torch.nn as nn
from transformers import AutoModel

class PokemonNER(nn.module):
    def __init__(self,model_name='distilbert-base-uncased',num_pokemon=8,dropout=0.3):
        super(PokemonNER,self).__init__()
        #load pretrained transformer
        self.transformer=AutoModel.from_pretrained(model_name)
        #get hidden size (768 for distilbert)
        hidden_size=self.transformer.config.hidden_size
        #dropout for regularisation
        self.dropout=nn.Dropout(dropout)

        #classifcation head
        self.classifier=nn.Linear(hidden_size,num_pokemon)

    def forward(self,input_ids,attention_mask):

        #pass through transformer
        outputs=self.transformer(input_ids=input_ids,attention_mask=attention_mask)

        cls_output=outputs.last_hidden_state[:,0,:]

        #apply dropout
        cls_output=self.dropout(cls_output)

        #GET POKEMON CLASS SCORES
        logits=self.classifier(cls_output)

        return logits