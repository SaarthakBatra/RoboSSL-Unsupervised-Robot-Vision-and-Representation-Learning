"""
SimCLR ViT (Vision Transformer) Module.

This module implements the SimCLR architecture using a Vision Transformer (ViT-Tiny) backbone. 
It operates on the same contrastive principles as the ResNet version, but leverages self-attention 
mechanisms instead of convolutions to extract global spatial representations.
"""

import logging
from dataclasses import dataclass
import torch
import torch.nn as nn
from modules.backbone import get_backbone

logger = logging.getLogger(__name__)

@dataclass
class SimCLRViTConfig:
    """
    Configuration parameters for SimCLR pretraining with a ViT backbone.
    
    Attributes:
        batch_size (int): Number of image pairs per batch.
        learning_rate (float): Base learning rate for the optimizer.
        temperature (float): The temperature parameter (tau) for the InfoNCE loss.
        epochs (int): Number of pretraining epochs.
        projection_dim (int): Dimensionality of the final projected latent vector.
        backbone (str): Identifier for the base encoder architecture (e.g., "vit_tiny").
    """
    batch_size: int = 128
    learning_rate: float = 3e-4
    temperature: float = 0.07
    epochs: int = 100
    projection_dim: int = 128
    backbone: str = "vit_tiny"

class SimCLRViT(nn.Module):
    """
    SimCLR architectural wrapper for Vision Transformers.
    
    Combines the ViT-Tiny feature encoder with a standard SimCLR non-linear projection head.
    The output of the ViT (typically the CLS token embedding) serves as the raw representation `h`.
    
    Args:
        config (SimCLRViTConfig): Configuration object containing architecture and projection parameters.
    """
    def __init__(self, config: SimCLRViTConfig):
        super().__init__()
        self.config = config
        
        # Instantiate the base encoder (ViT-Tiny) without pretrained weights
        self.backbone = get_backbone(config.backbone, pretrained=False)
        embed_dim = self.backbone.embed_dim
        
        # Projection Head: A 2-layer MLP mapping the ViT embedding to the contrastive space
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, config.projection_dim)
        )
        logger.info("✅ [SSL] SimCLR ViT model initialized with backbone: %s", config.backbone)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass executing feature extraction and non-linear projection.
        
        Args:
            x (torch.Tensor): A batch of augmented images of shape (B, C, H, W).
            
        Returns:
            torch.Tensor: The projected embeddings of shape (B, projection_dim) ready for InfoNCE loss calculation.
        """
        # Feature extraction (h): extracts the CLS token from the ViT backbone
        h = self.backbone(x)
        # Projection (z): maps representation to contrastive loss space
        z = self.projection_head(h)
        return z
