from dataclasses import dataclass
from torch import nn
from torch.nn import functional
import torch

@dataclass
class ModelConfig:
    vocab_size:int
    d_model:int
    max_seq_len: int # context length
    num_heads:int
    num_layers:int
    dropout:float





class EmbeddingLayer(nn.Module):
    def __init__(self,model_config:ModelConfig):
        super().__init__()

        """
        Always remember that embedding layer is not actually a neural laer with any activation function ,
        its just an 2d matrix lookup the matrix size is (vocab_size,d_model) but but but the d_model here is lets one array
         so that array is already have learnable parameter means in our case that 32 dim arrays have the values from the training 
         for e.g:
         token_embeding[1] will be the embeding of token id 1 which is 32 dim embedding array
        """
        self.token_embeddings=nn.Embedding(model_config.vocab_size,model_config.d_model)
        self.pos_embeddings = nn.Embedding(model_config.max_seq_len,model_config.d_model)

    def forward(self,token_ids):
        pos_ids = torch.arange(token_ids.shape[1],device=token_ids.device)
        embedding = self.token_embeddings(token_ids) + self.pos_embeddings(pos_ids)
        return embedding


class MultiHeadAttention(nn.Module):
    def __init__(self,model_config:ModelConfig):
        super().__init__()

        self.config = model_config
        # initialize q,k,v
        self.w_q = nn.Linear(self.config.d_model,self.config.d_model,bias=False)
        self.w_k = nn.Linear(self.config.d_model,self.config.d_model,bias=False)
        self.w_v = nn.Linear(self.config.d_model,self.config.d_model,bias=False)

        self.register_buffer(
                            "casual_mask", 
                            torch.tril(
                                torch.ones(
                                    self.config.max_seq_len, 
                                    self.config.max_seq_len
                                    )
                                )
                        )
        
        self.head_dim = self.config.d_model//self.config.num_heads
        

        self.w_o = nn.Linear(self.config.d_model,self.config.d_model,bias=False)

    def forward(self,x):
        # here x is the embeding and not raw x  and b is batch size, t is the current sequence length and d_model is hidden dimension
        # shape of x -> (b,t,d_model)
        q = self.w_q(x) # (b,t,d_model)
        k = self.w_k(x) # (b,t,d_model)
        v = self.w_v(x) # (b,t,d_model)

        q = torch.reshape(q,(x.shape[0],x.shape[1],self.config.num_heads,self.head_dim))  # (b,t,num_head,head_dim)
        k = torch.reshape(k,(x.shape[0],x.shape[1],self.config.num_heads,self.head_dim))  # (b,t,num_head,head_dim)
        v = torch.reshape(v,(x.shape[0],x.shape[1],self.config.num_heads,self.head_dim))  # (b,t,num_head,head_dim)


        q = q.transpose(1,2) # (b,num_head,t,head_dim)
        k = k.transpose(1,2) # (b,num_head,t,head_dim)
        v = v.transpose(1,2) # (b,num_head,t,head_dim)

        scores = q @ k.transpose(-2,-1) / (self.head_dim ** 0.5) # (b,num_head,t,t)
        mask = self.casual_mask[:x.shape[1],:x.shape[1]] # (t,t) #type:ignore
        masked_score = scores.masked_fill(mask==0,float("-inf")) # (b,num_head,t,t)
        attention_weights = torch.softmax(masked_score,dim = -1) # (b,num_head,t,t)
        context_vector = attention_weights @ v # (b,num_head,t,head_dim)

        context_vector = context_vector.transpose(1,2) # (b,t,num_head,head_dim) 
        context_vector = context_vector.contiguous().view(x.shape) # (b,t,d_model)
        return self.w_o(context_vector) #(b,t,d_model) which is same as the input embedding 


class FeedForward(nn.Module):
    def __init__(self,model_config:ModelConfig):
        super().__init__()
        self.config = model_config
        self.model = nn.Sequential(
            nn.Linear(self.config.d_model,4*self.config.d_model),
            nn.GELU(),
            nn.Linear(4*self.config.d_model,self.config.d_model)
        )

    def forward(self,x):
        return self.model(x)

class DecoderBlock(nn.Module):
    def __init__(self,model_config:ModelConfig):
        super().__init__()

        self.config = model_config
        self.attention_layer = MultiHeadAttention(model_config)
        self.ffn = FeedForward(model_config)
        self.ln_1 =  nn.LayerNorm(model_config.d_model) # before attention layer
        self.ln_2 =  nn.LayerNorm(model_config.d_model) # before feed forward layer

    def forward(self,x):
        x =  x+self.attention_layer(self.ln_1(x))
        x = x+ self.ffn(self.ln_2(x))
        return x

class Transformer(nn.Module):
    def __init__(self,model_config:ModelConfig):
        super().__init__()
        self.config = model_config
        self.embedding_layer = EmbeddingLayer(model_config)
        self.drop = nn.Dropout(model_config.dropout)
        self.block = nn.ModuleList([DecoderBlock(model_config) for _ in range(model_config.num_layers)])
        self.ln_f = nn.LayerNorm(model_config.d_model)
        self.lm_head = nn.Linear(model_config.d_model,model_config.vocab_size,bias=False)
        self.lm_head.weight = self.embedding_layer.token_embeddings.weight

        self.apply(self._init_weights)

    def _init_weights(self,module):
        if isinstance(module, nn.Linear):
            module.weight = torch.nn.init.normal_(module.weight,mean=0.0,std=0.02)
            if module.bias is not None:
                module.bias = torch.nn.init.zeros_(module.bias)#type:ignore
        elif isinstance(module, nn.Embedding):
            module.weight = nn.init.normal_(module.weight,mean=0,std=0.02)

        
    def forward(self,x,targets=None):
        embedding = self.embedding_layer(x)
        out = self.drop(embedding)
        for i in range(self.config.num_layers):
            out = self.block[i](out)

        out_norm = self.ln_f(out)
        logits = self.lm_head(out_norm)
        loss = None
        if targets is not None:
            loss = functional.cross_entropy(
                logits.view(-1,self.config.vocab_size),
                targets.view(-1))
        return logits,loss

    def generate(self,idx,max_new_tokens,temperature=1.0,top_k=None,eot_token=None):
        for _ in range(max_new_tokens):
           
            idx_cond = idx[:,-self.config.max_seq_len:] #index conditional
            logits,_ = self(idx_cond)
            curr_id=0
            last_token = logits[:,-1,:]
            if temperature == 0.0: 
                curr_id = torch.argmax(last_token,dim=-1,keepdim=True)
            elif temperature > 0:
                last_token = last_token/temperature 
                if top_k is not None:
                    cutoff,_ = torch.topk(last_token,k=top_k)
                    last_token = last_token.masked_fill(last_token<cutoff[:,[-1]],float("-inf"))
                probs = functional.softmax(last_token,dim=-1)
                curr_id = torch.multinomial(probs,num_samples=1)
            
            if eot_token is not None and curr_id.item() == eot_token: #type:ignore
                break
            idx = torch.cat((idx, curr_id), dim=1) #type:ignore
            

        return idx