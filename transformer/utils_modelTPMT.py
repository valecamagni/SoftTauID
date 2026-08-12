#/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 11 13:23:23 2023

@author: valentinacamagni
"""

#_________________________________LIBRERIES____________________________________

import torch
import torch.nn as nn
from typing import Optional


# _____________________________INPUT EMBEDDING_________________________________


def identity(x):
    return x



class ParticleEmbedding(nn.Module):
    """
    ParticleEmbedding allows to convert the original sentence (event) into words 
    (particles) or vectors of 128 dimension, each one encoded from the input particle 
    features using 3-layer MLP with (128, 512, 128) nodes, each layer with GELU and LN  
    in between for normalization.
    
    Args:
        input_dim : number of input features for each particle in the event 
        dims : list of nodes for each of the 3-layer MLP
               the last element of the list is the number of expected features 
               in the encoder/decoder inputs (in the paper d_model): 128, also
               called 'embedding size'
        
    """
    
    # Constructor 
    def __init__(self, input_dim, dims, activation='gelu'):
        super().__init__()

        module_list = []
        for dim in dims:
            module_list.extend([
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, dim),
                nn.GELU() if activation == 'gelu' else nn.ReLU(),
            ])
            input_dim = dim
        self.embed = nn.Sequential(*module_list)

    def forward(self, x):
        # x: (batch, seq_len, input_features)
        return self.embed(x) # (batch, seq_len, d_model)



# __________________________INTERACTION EMBEDDING______________________________
#%%

class InteractionsEmbedding(nn.Module):
    """
    InteractionsEmbedding allows to convert the interaction features into 
    vectors of 8 dimension, each one encoded using a 4-layer pointwise 1D convolution 
    with (64, 64, 64, 8) channels with GELU nonlinearity and batch normalization 
    in between to yield a d' = 8 dimensional interaction matrix
    
    Args:
        input_dim : number of input paire-wise features for each pair of particles 
                    in the event 
        dims : list of nodes for each of the 4-layer pointwise 1D convolution
               the last element of the list is the number of expected features 
               in the encoder MHA mask
    
    Interaction Features (4): 
        lnDELTA, lnKT, lnZ, lnM2
    """
    
    # Constructor 
    def __init__(self, pair_dim, dims, activation='gelu'):
        super().__init__()
        # Module list is a way to organize a list of modules 
        # in this case we need 4 times the same list of layers 
        module_list = []
        for dim in dims:
            module_list.extend([
                nn.Conv1d(pair_dim, dim, 1),
                nn.BatchNorm1d(dim),
                nn.GELU() if activation == 'gelu' else nn.ReLU(),
            ])
            pair_dim = dim
        self.embed = nn.Sequential(*module_list)

    def forward(self, x):
        # x: (batch, pair_features, seq_len, seq_len)
        if x != None:
            batch_size, pair_features, seq_len, seq_len_2 = x.size()
            x = x.view(-1, pair_features, seq_len*seq_len_2)
            x = self.embed(x)
            x = x.view(-1, 8, seq_len, seq_len_2)
        else: 
            x = x
        return x # (batch, d', seq_len, seq_len)


#%%

#_____________________________ADD & NORM LAYER_________________________________



class LayerNormalization(nn.Module):
    
    """
    Every word of a sentence has some features, numbers.
    For each one we calculate mean and variance independently from the other words 
    of the sentence. Then we calculate the new values for each word through its 
    own mean and variance.
    We want the model to have the possibility to amplify these values so 
    2 PARAMETERS are learned during training:
        - ALPHA (multiplicative)
        - BIAS (additive) 
        
        
    Note: it is applied to each batch for each word in the sentence, 
          along the embedding dimension is calculated the mean and the variance, 
          each number is normalized through them
        
    
    """
    
    # Constructor
    def __init__(self, eps:float=10**-6) -> None:
        
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1)) 
        self.bias = nn.Parameter(torch.zeros(1)) 

    def forward(self, x):
        mean = x.mean(dim = -1, keepdim = True) # (batch, seq_len, 1) 
        std = x.std(dim = -1, keepdim = True) # (batch, seq_len, 1)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias




#____________________________FEED-FORWARD LAYER________________________________



class FeedForwardBlock(nn.Module):
    
    """
    Fully-connected layer that the model uses both in the encoder and decoder.
    It consists of two linear transformations with a ReLU activation in between:

                        FFN(x) = max(0, xW1 + b1)W2 + b2
                        
    Args: 
        d_model : embedding_size 
        d_ff : inner-layer dimensionality (up to factor 4 with respect to d_model)
               (d_model = 128 --> d_ff = 512)
        dropout : 0.1 
    """

    # Constructor 
    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff) # W1 and b1 (because bias for default is True)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, d_model) # W2 and b2 (because bias for default is True)

    def forward(self, x):
        # (batch, seq_len, d_model) --> (batch, seq_len, d_ff) --> (batch, seq_len, d_model)
        #                        linear_1                   linear_2
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))))




#____________________________RESIDUAL CONNECTION_______________________________


# between the Add&Norm and the previous layer
class ResidualConnection(nn.Module):

        """
        Output from the first Add&Norm is taken from the FF, pass through the second
        Add&Norm and then is combined with this output. 
        ResidualConnection is the layer that manages this skip connection 
        """

        # Constructor
        def __init__(self, dropout: float) -> None:
            super().__init__()
            self.dropout = nn.Dropout(dropout) 
            self.norm = LayerNormalization()

        def forward(self, x, sublayer): # sublayer: previous layer 
            return x + self.dropout(sublayer(self.norm(x)))


#class ResidualConnection(nn.Module):
#    def __init__(self, sublayer: nn.Module, dropout: float) -> None:
#        super().__init__()
#        self.sublayer = sublayer
#        self.dropout = nn.Dropout(dropout)
#        self.norm = LayerNormalization()

#    def forward(self, x):
#        return x + self.dropout(self.sublayer(self.norm(x)))

#________________________________ENCODER_______________________________________



class EncoderBlock(nn.Module):

    """
    All the previous layers are combined in the encoder block, repeated N times
    the output of the previous is sent to the next one
    The output of the last one is sent to the decoder 
    Encoder will contain: 
        - Multi-head attention
        - 2 Add & Norm 
        - 1 Feed Forward 
    """

    def __init__(self, feed_forward_block: FeedForwardBlock, d_model: int, h: int, dropout: float) -> None:

        super().__init__()

        self.self_attention_block = nn.MultiheadAttention(d_model, h, dropout, batch_first = True)
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)]) # we need two residual connections

    def forward(self, x, padding_mask, interaction_mask):
        if interaction_mask != None:
            batch_size = interaction_mask.size(0)
            h = interaction_mask.size(1)
            L =  interaction_mask.size(2)
            S =  interaction_mask.size(3)
            interaction_mask = interaction_mask.view(batch_size * h, L, S)

            x, attn_weights = self.self_attention_block(x, x, x, key_padding_mask = padding_mask, attn_mask = interaction_mask, average_attn_weights = False)
        else:
            x, attn_weights = self.self_attention_block(x, x, x, key_padding_mask = padding_mask, average_attn_weights = False)
        x = self.residual_connections[0](x, identity)  # Pass only attention layer's output (without weights)
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x, attn_weights


#class EncoderBlock(nn.Module):
#
#    def __init__(self, feed_forward_block, d_model: int, h: int, dropout: float):
#        super().__init__()

#        self.self_attention_block = nn.MultiheadAttention(
#            d_model, h, dropout, batch_first=True
#        )
#
#        self.feed_forward_block = feed_forward_block
#
#        # norm + dropout per attention
#        self.norm1 = LayerNormalization()
#        self.dropout1 = nn.Dropout(dropout)

#        # residual FF
#        self.residual_ff = ResidualConnection(feed_forward_block, dropout)
#
#    def forward(self, x, padding_mask, interaction_mask):
#
#        if interaction_mask is not None:
#            batch_size = interaction_mask.size(0)
#            h = interaction_mask.size(1)
#            L = interaction_mask.size(2)
#            S = interaction_mask.size(3)
#            interaction_mask = interaction_mask.view(batch_size * h, L, S)

#            attn_out, attn_weights = self.self_attention_block(
#                x, x, x,
#                key_padding_mask=padding_mask,
#                attn_mask=interaction_mask,
#                average_attn_weights=False
#            )
#        else:
#            attn_out, attn_weights = self.self_attention_block(
#                x, x, x,
#                key_padding_mask=padding_mask,
#                average_attn_weights=False
#            )

#        # residual attenzione (manuale)
#        x = x + self.dropout1(attn_out)
#        x = self.norm1(x)
#
#        # residual feed-forward (modulare)
#        x = self.residual_ff(x)

#        return x, attn_weights


# The encoder is made up of several of n **EncoderBlock**
class Encoder(nn.Module):
    # list of layers, applied one after another, so we give a module list 
    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization() # at the end LN

    def forward(self, x, padding_mask, interaction_mask):
        all_attn_weights = []
        for layer in self.layers: 
            x, attn_weights = layer(x, padding_mask, interaction_mask)
            all_attn_weights.append(attn_weights)
        x = self.norm(x) #Last Norm
        return x, all_attn_weights



#_______________________________________________________CROSS_ATTENTION_______________________________________________________



class Cross_Attention(nn.Module):

    def __init__(self, feed_forward_block: FeedForwardBlock, d_model: int, h: int, dropout: float) -> None:
        super().__init__()
        self.h = h
        self.cross_attention_block = nn.MultiheadAttention(d_model, h, dropout, batch_first = True)
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(dropout) for _ in range(2)]) # 2 skip connections 

    def forward(self, encoder_output_tauprod, encoder_output_tau, st_padding):
        if st_padding!= None:
            batch_size = st_padding.size(0)
            L =  st_padding.size(1)
            S =  st_padding.size(2)
            attn_mask_expanded = st_padding.unsqueeze(1).repeat(1, self.h, 1, 1)
            attn_mask_expanded = attn_mask_expanded.view(batch_size *self.h, L, S)

            x, attn_weights = self.cross_attention_block(encoder_output_tau, encoder_output_tauprod, encoder_output_tauprod, attn_mask = attn_mask_expanded, average_attn_weights = False)
        else: 
            x, attn_weights = self.cross_attention_block(encoder_output_tau, encoder_output_tauprod, encoder_output_tauprod, average_attn_weights = False)
        x = self.residual_connections[0](x, lambda x: x) 
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x, attn_weights



# N times the **CrossBlock**
class Cross(nn.Module):

    def __init__(self, layers: nn.ModuleList) -> None:
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization()

    def forward(self, encoder_output_tauprod, encoder_output_tau, sc_padding):
        all_attn_weights = []
        for layer in self.layers:
            x, attn_weights = layer(encoder_output_tauprod, encoder_output_tau, sc_padding)
            all_attn_weights.append(attn_weights)
        x = self.norm(x)
        return x, all_attn_weights
