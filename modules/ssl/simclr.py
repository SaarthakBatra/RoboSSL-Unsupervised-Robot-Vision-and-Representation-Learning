"""
SimCLR (Simple Framework for Contrastive Learning of Visual Representations) Module.

This module implements the SimCLR architecture using a ResNet-18 backbone. 
SimCLR maximizes agreement between differently augmented views of the same data example 
via a contrastive loss (InfoNCE) in the latent space.

Key components:
1. Base Encoder: Extracts representations from augmented data examples.
2. Projection Head: A non-linear MLP that maps representations to the space where contrastive loss is applied.
"""

import logging
from dataclasses import dataclass
import torch
import torch.nn as nn
from modules.backbone import get_backbone

logger = logging.getLogger(__name__)

@dataclass
class SimCLRConfig:
    """
    Configuration parameters for SimCLR pretraining.
    
    Attributes:
        batch_size (int): Number of image pairs per batch. Higher is critical for SimCLR to provide enough negative samples.
        learning_rate (float): Base learning rate for the Adam optimizer.
        temperature (float): The temperature parameter (tau) for the InfoNCE loss, scaling the cosine similarities.
        epochs (int): Number of pretraining epochs.
        projection_dim (int): Dimensionality of the final projected latent vector (where InfoNCE is computed).
        backbone (str): Identifier for the base encoder architecture (e.g., "resnet18").
    """
    batch_size: int = 128
    learning_rate: float = 3e-4
    temperature: float = 0.07
    epochs: int = 100
    projection_dim: int = 128
    backbone: str = "resnet18"

class SimCLR(nn.Module):
    """
    SimCLR architectural wrapper combining a base feature encoder with a non-linear projection head.
    
    The projection head is only used during unsupervised pretraining to map representations to a lower-dimensional
    space. For downstream tasks (like depth or motion estimation), the projection head is discarded, and the 
    raw representations from the base encoder (`self.backbone`) are used directly.
    
    Args:
        config (SimCLRConfig): Configuration object containing architecture and projection parameters.
    """
    def __init__(self, config: SimCLRConfig):
        super().__init__()
        self.config = config
        
        # Instantiate the base encoder (ResNet-18) without pretrained weights,
        # as we are pretraining it from scratch using our custom robotic dataset.
        self.backbone = get_backbone(config.backbone, pretrained=False)
        embed_dim = self.backbone.embed_dim
        
        # Projection Head: A 2-layer MLP (Linear -> ReLU -> Linear)
        # Research shows that computing the contrastive loss on the projected vector (z) 
        # instead of the raw representation (h) preserves more information in (h) for downstream tasks.
        self.projection_head = nn.Sequential(
            nn.Linear(embed_dim, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, config.projection_dim)
        )
        logger.info("✅ [SSL] SimCLR model initialized with backbone: %s", config.backbone)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass executing feature extraction and non-linear projection.
        
        Args:
            x (torch.Tensor): A batch of augmented images of shape (B, C, H, W).
            
        Returns:
            torch.Tensor: The projected embeddings of shape (B, projection_dim) ready for InfoNCE loss calculation.
        """
        # Feature extraction (h): maps input image to representation space
        h = self.backbone(x)
        # Projection (z): maps representation to contrastive loss space
        z = self.projection_head(h)
        return z
