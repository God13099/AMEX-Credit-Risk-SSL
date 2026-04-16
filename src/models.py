"""
Core Model Architectures and Data Loaders for AMEX Credit Risk SSL.
This module contains the memory-efficient dataset class, self-supervised 
learning components, and the backbone Contrastive Transformer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np
import json
import os

# ==========================================
# 1. Dataset Module
# ==========================================
class AmexMemmapDataset(Dataset):
    """
    A memory-efficient PyTorch Dataset for handling massive sequential financial data
    using numpy.memmap. Designed to handle extreme 0.1% label scarcity scenarios.
    """
    def __init__(self, bin_file, meta_file, len_file, target_file=None):
        # Load metadata
        with open(meta_file, 'r') as f:
            self.meta = json.load(f)
        
        self.shape = tuple(self.meta['shape']) 
        self.num_features = self.shape[2]
        
        # Memory-mapped data (does not occupy RAM)
        self.data = np.memmap(bin_file, dtype=self.meta['dtype'], mode='r', shape=self.shape)
        
        # Load true sequence lengths
        self.lengths = np.load(len_file)
        
        # Load targets if available (for downstream fine-tuning)
        if target_file and os.path.exists(target_file):
            self.targets = np.load(target_file)
        else:
            self.targets = None
            
    def __len__(self):
        return self.shape[0]

    def __getitem__(self, idx):
        # 1. Load features (Copy is required to convert to Tensor)
        x = torch.from_numpy(self.data[idx].copy())
        
        # 2. Load length
        seq_len = self.lengths[idx]
        
        # 3. Generate padding mask (True = Padding, False = Valid)
        mask = torch.ones(13, dtype=torch.bool)
        if seq_len > 0:
            valid_start = 13 - min(seq_len, 13)
            mask[valid_start:] = False 
            
        # 4. Return with or without target
        if self.targets is not None:
            y = torch.tensor(self.targets[idx], dtype=torch.float32)
            return x, y, mask
        return x, mask


# ==========================================
# 2. Data Augmentation & Pooling Modules
# ==========================================
class SafeTemporalAugmentator:
    """
    Applies random masking to valid temporal steps only, preventing
    the corruption of zero-padded regions during Self-Supervised Learning.
    """
    def __init__(self, mask_ratio=0.3):
        self.mask_ratio = mask_ratio
    
    def __call__(self, x, padding_mask):
        B, T, F_dim = x.shape
        x_aug = x.clone()
        
        # Generate random mask & ensure masking only valid areas
        rand_mask = torch.rand((B, T), device=x.device) < self.mask_ratio
        valid_aug_mask = rand_mask & (~padding_mask)
        
        valid_aug_mask = valid_aug_mask.unsqueeze(-1)
        x_aug = x_aug.masked_fill(valid_aug_mask, 0)
        return x_aug

def masked_mean_pooling(features, padding_mask):
    """
    Safely computes the mean of temporal features by explicitly ignoring 
    padded timesteps. Prevents dilution of representations.
    """
    valid_mask = (~padding_mask).float().unsqueeze(-1) # (B, T, 1)
    summed = (features * valid_mask).sum(dim=1)
    denom = valid_mask.sum(dim=1).clamp(min=1.0)
    return summed / denom


# ==========================================
# 3. Network Architectures
# ==========================================
class ContrastiveTransformer(nn.Module):
    """
    The core backbone model. A Pre-LayerNorm Transformer Encoder equipped 
    with dynamic temporal pooling for highly sparse sequential data.
    """
    def __init__(self, input_dim, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Rigorous positional encoding registration
        self.register_buffer("pos_encoder", torch.randn(1, 13, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, 
            batch_first=True, norm_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Projector for InfoNCE Loss (used only in SSL pre-training)
        self.projector = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 64) 
        )

    def forward(self, x, padding_mask, return_projection=True):
        """
        If return_projection is False, it skips the MLP head and returns 
        the raw 128-D representations (used for Fine-Tuning).
        """
        x = self.input_proj(x) + self.pos_encoder
        feats = self.transformer(x, src_key_padding_mask=padding_mask)
        representation = masked_mean_pooling(feats, padding_mask)
        
        if return_projection:
            return self.projector(representation)
        return representation


class FineTuneModel(nn.Module):
    """
    Downstream classification head attached to the frozen/unfrozen backbone.
    """
    def __init__(self, backbone, hidden_dim=128):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

    def forward(self, x, padding_mask):
        # Get raw representation without SSL projection head
        rep = self.backbone(x, padding_mask, return_projection=False)
        return self.classifier(rep).squeeze(-1)


# ==========================================
# 4. Loss Functions
# ==========================================
class InfoNCELoss(nn.Module):
    """
    Contrastive Loss to maximize agreement between differently augmented 
    views of the same temporal sequence.
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i, z_j):
        batch_size = z_i.shape[0]
        
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        z = torch.cat([z_i, z_j], dim=0)
        
        sim_matrix = torch.matmul(z, z.T) / self.temperature
        
        labels = torch.cat([
            torch.arange(batch_size) + batch_size,
            torch.arange(batch_size)
        ]).to(z.device)
        
        mask = torch.eye(2 * batch_size, dtype=torch.bool).to(z.device)
        sim_matrix = sim_matrix.masked_fill(mask, -1e4)
        
        return F.cross_entropy(sim_matrix, labels)