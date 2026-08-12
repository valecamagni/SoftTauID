
#_________________________________LIBRERIES____________________________________

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from utils_modelTPMT import ParticleEmbedding, Encoder, EncoderBlock, FeedForwardBlock



class CombinedLossBalanced(nn.Module):
    def __init__(self, warmup_epochs=10, total_epochs=50):
        super().__init__()
        self.cls_loss_fn = nn.BCEWithLogitsLoss()    # per genuine vs fake
        self.reg_loss_fn = nn.MSELoss()              # regression
        self.charge_loss_fn = nn.BCEWithLogitsLoss() # charge

        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs

    def forward(self, epoch, class_logit, regression_vz, regression_pt, charge_logit,
                class_labels, regression_targets_vz, regression_targets_pt, charge_labels):

        # --- 1. impostazione dinamica dei pesi ---
        if epoch < self.warmup_epochs:
            # warm-up: focus sulla classificazione
            lambda_cls = 100.0
            lambda_reg_pt = 0.1
            lambda_reg_vz = 0.1
            lambda_charge = 0.1
        else:
            # fase di fine-tuning: bilanciamento
            lambda_cls = 10.
            lambda_reg_pt = 0.2
            lambda_reg_vz = 0.2
            lambda_charge = 0.2

        # --- 2. classification loss (tutti i jets) ---
        cls_loss = self.cls_loss_fn(class_logit, class_labels.float())

        # --- 3. mask sui tau genuini ---
        signal_mask = (class_labels == 1)

        # --- 4. regression e charge loss solo sui tau veri ---
        if signal_mask.any():
            # normalizzazione per bilanciare scale
            vz_var = regression_targets_vz[signal_mask].var() + 1e-6
            pt_var = regression_targets_pt[signal_mask].var() + 1e-6

            reg_loss_vz = self.reg_loss_fn(regression_vz[signal_mask],
                                          regression_targets_vz[signal_mask]) / vz_var
            reg_loss_pt = self.reg_loss_fn(regression_pt[signal_mask],
                                          regression_targets_pt[signal_mask]) / pt_var
            charge_loss = self.charge_loss_fn(charge_logit[signal_mask],
                                             charge_labels[signal_mask].float())
        else:
            # tensori scalari con requires_grad=True per backprop
            reg_loss_vz = torch.tensor(0.0, device=class_logit.device, requires_grad=True)
            reg_loss_pt = torch.tensor(0.0, device=class_logit.device, requires_grad=True)
            charge_loss = torch.tensor(0.0, device=class_logit.device, requires_grad=True)

        # --- 5. loss totale ---
        total_loss = lambda_cls * cls_loss + \
                     lambda_reg_vz * reg_loss_vz + \
                     lambda_reg_pt * reg_loss_pt + \
                     lambda_charge * charge_loss

        return total_loss, lambda_cls * cls_loss, lambda_reg_vz * reg_loss_vz, \
               lambda_reg_pt * reg_loss_pt, lambda_charge * charge_loss




class CombinedLoss(nn.Module):
    def __init__(self, lambda_cls = 1.0, lambda_reg_pt=1.0, lambda_charge=1.0): 
        super().__init__()
        self.cls_loss_fn = nn.BCEWithLogitsLoss()    # per genuine vs fake
        self.reg_loss_fn = nn.MSELoss()              # regression
        self.charge_loss_fn = nn.BCEWithLogitsLoss() # charge
        self.lambda_cls = lambda_cls
        self.lambda_reg_pt = lambda_reg_pt
        self.lambda_charge = lambda_charge

    def forward(self, class_logit, regression_pt, charge_logit,
                class_labels, regression_targets_pt, charge_labels):


        # Classification loss (genuine vs fake)
        cls_loss = self.cls_loss_fn(class_logit, class_labels.float())

        # Mask on genuine taus
        signal_mask = (class_labels == 1)

        # Regression and charge loss only on genuine taus
        if signal_mask.any():
            reg_loss_pt = self.reg_loss_fn(regression_pt[signal_mask], regression_targets_pt[signal_mask])
            charge_loss = self.charge_loss_fn(charge_logit[signal_mask], charge_labels[signal_mask].float())
        else:
            reg_loss_pt = torch.tensor(0.0, device=class_logit.device)
            charge_loss = torch.tensor(0.0, device=class_logit.device)

        # Total loss 
        total_loss = self.lambda_cls * cls_loss + self.lambda_reg_pt * reg_loss_pt + self.lambda_charge * charge_loss

        return total_loss, self.lambda_cls * cls_loss,  self.lambda_reg_pt * reg_loss_pt, self.lambda_charge * charge_loss



class AttentionPooling(nn.Module):
    def __init__(self, input_dim, hidden_dim=64):
        super(AttentionPooling, self).__init__()
        # MLP to compute a score per token 
        self.score_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)  # output: 1 score per token
        )

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        scores = self.score_layer(x)            # (batch, seq_len, 1)
        weights = F.softmax(scores, dim=1)      # normalize across sequence
        pooled = torch.sum(weights * x, dim=1)  # weighted sum → (batch, input_dim)
        return pooled



class ProjectionLayer(nn.Module):
    def __init__(self, input_dim, num_classes, pooling_type='mean'):
        super(ProjectionLayer, self).__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.pooling_type = pooling_type
        self.pooling_layer = self.get_pooling_layer(pooling_type)
        self.linear1 = nn.Linear(input_dim, 64)  
        self.linear2 = nn.Linear(64, 32)  
        
        # Heads
        self.linear_classifier = nn.Linear(32, num_classes)      # genuine/fake tau (logit)
        self.linear_regressor_pt = nn.Linear(32, 1)    # regression pt
        self.linear_charge = nn.Linear(32, num_classes)          # charge binaria (logit)

    def get_pooling_layer(self, pooling_type):
        if pooling_type == 'mean':
            return nn.AdaptiveAvgPool1d(1)
        elif pooling_type == 'max':
            return nn.AdaptiveMaxPool1d(1)
        elif pooling_type == "attention":
            return AttentionPooling(input_dim=self.input_dim)  
        else:
            raise ValueError("Pooling type not supported.")

    def forward(self, encoder_output):
        if self.pooling_type in ['mean', 'max']:
            pooled_output = self.pooling_layer(encoder_output.permute(0, 2, 1)).squeeze(-1)
        else:  # attention
            pooled_output = self.pooling_layer(encoder_output)
        
        x = torch.relu(self.linear1(pooled_output))
        x = torch.relu(self.linear2(x))
        
        # Logits
        class_logit = self.linear_classifier(x).squeeze(-1)
        regression_pt = self.linear_regressor_pt(x).squeeze(-1)
        charge_logit = self.linear_charge(x).squeeze(-1)

        return class_logit, regression_pt, charge_logit




#_________________________________________________MODEL____________________________________________________

class MultiScaleTransformer(nn.Module):

    def __init__(self, 
                 particle_embed: ParticleEmbedding, encoder: Encoder, 
                 projection_layer: ProjectionLayer) -> None:
        super().__init__()
        self.particle_embed= particle_embed
        self.encoder = encoder
        self.projection_layer = projection_layer

    def embedding(self, particles):
        """
        Creates embeddings and combines them for the transformer input.
        Handles the case where `tauprod` is not used.
        """
        # Embedding for all components
        particles = self.particle_embed(particles)
        return particles

    def encode(self, particles, padding_mask, interaction_mask):
        return self.encoder(particles, padding_mask, interaction_mask)
    
    def project(self, x):
        return self.projection_layer(x)

    # for ONNX export
    def forward(self, particles, padding_masks):
        out_embedding = self.embedding(particles)
        encoder_output, _ = self.encode(out_embedding, padding_masks, None)
        class_logits, reg_pt, charge_logits = self.project(encoder_output)

        return class_logits, reg_pt, charge_logits
    
    

def build_transformer(input_features: int, num_classes: int, embed_dim: [], pooling_type = str,  N_enc: int=1, h: int=8, dropout: float=0.1, d_ff: int=512) -> MultiScaleTransformer:
    """
    Builds the transformer model.
    """
    # Create the embedding layers
    particle_embed = ParticleEmbedding(input_features, embed_dim)

    # Create the encoder blocks
    encoder_blocks = []
    for _ in range(N_enc):
        feed_forward_block = FeedForwardBlock(embed_dim[-1], d_ff, dropout)
        encoder_block = EncoderBlock(feed_forward_block, embed_dim[-1], h, dropout)
        encoder_blocks.append(encoder_block)
    
    # Create the encoder 
    encoder = Encoder(nn.ModuleList(encoder_blocks))

    # Create the projection layer
    proj = ProjectionLayer(embed_dim[-1], num_classes, pooling_type)

    # Create the transformer
    transformer = MultiScaleTransformer(
        particle_embed, encoder, proj
    )
    
    # Initialize the parameters
    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p) 
    
    return transformer