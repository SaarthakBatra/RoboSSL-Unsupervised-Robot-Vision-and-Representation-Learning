"""
BYOL ViT (Bootstrap Your Own Latent with Vision Transformer) Module.

This module implements the BYOL architecture using a Vision Transformer (ViT-Tiny) backbone.
BYOL dispenses with negative samples and relies on two asymmetric neural networks:
the online network (which predicts) and the target network (which provides regression targets).
The ViT backbone processes image patches instead of standard convolutions.

Key components:
1. Online Network: Comprises a ViT encoder, a projector, and a predictor. Actively trained.
2. Target Network: Comprises a ViT encoder and a projector. Updated via EMA.
"""

import logging
from dataclasses import dataclass
import torch
import torch.nn as nn
from modules.backbone import get_backbone

logger = logging.getLogger(__name__)

@dataclass
class BYOLViTConfig:
    """
    Configuration parameters for BYOL pretraining with a ViT backbone.
    
    Attributes:
        batch_size (int): Number of image pairs per batch.
        learning_rate (float): Base learning rate for the optimizer.
        weight_decay (float): L2 regularization factor.
        target_momentum (float): The exponential moving average (EMA) momentum coefficient for updating the target network.
        epochs (int): Number of pretraining epochs.
        projection_hidden_dim (int): Dimensionality of the hidden layer in the projector.
        projection_out_dim (int): Output dimensionality of the projector.
        predictor_hidden_dim (int): Dimensionality of the hidden layer in the predictor.
        backbone (str): Identifier for the base encoder architecture (e.g., "vit_tiny").
    """
    batch_size: int = 128
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    target_momentum: float = 0.99
    epochs: int = 200
    projection_hidden_dim: int = 4096
    projection_out_dim: int = 256
    predictor_hidden_dim: int = 4096
    backbone: str = "vit_tiny"

class BYOLHead(nn.Module):
    """
    BYOL Projection or Predictor Head.
    
    A standard Multi-Layer Perceptron (MLP) consisting of a linear layer, Batch Normalization, 
    ReLU activation, and a final linear layer. Used for both the projector and the predictor.
    
    Args:
        in_dim (int): Input feature dimension.
        hidden_dim (int): Hidden layer dimension.
        out_dim (int): Output projection dimension.
    """
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the MLP head.
        
        Args:
            x (torch.Tensor): Input features Tensor of shape [Batch_Size, in_dim]
            
        Returns:
            torch.Tensor: Projected features Tensor of shape [Batch_Size, out_dim]
        """
        return self.net(x)

class BYOLViT(nn.Module):
    """
    BYOL model architecture containing interacting online and target networks using ViT-Tiny.
    
    Args:
        config (BYOLViTConfig): Configuration object containing dimensions and momentum parameters.
    """
    def __init__(self, config: BYOLViTConfig):
        super().__init__()
        self.config = config
        
        # ----- Online Network -----
        # This network actively learns and is updated via gradient descent.
        self.online_encoder = get_backbone(config.backbone, pretrained=False)
        embed_dim = self.online_encoder.embed_dim  # For ViT-Tiny, this should be 192
        
        # Maps the encoder representation to a lower-dimensional space.
        self.online_projector = BYOLHead(
            embed_dim, config.projection_hidden_dim, config.projection_out_dim
        )
        # Tries to predict the target network's projection from the online projection.
        self.online_predictor = BYOLHead(
            config.projection_out_dim, config.predictor_hidden_dim, config.projection_out_dim
        )
        
        # ----- Target Network -----
        # Provides the regression targets for the online network.
        # Its weights are a slow-moving EMA of the online network's weights.
        self.target_encoder = get_backbone(config.backbone, pretrained=False)
        self.target_projector = BYOLHead(
            embed_dim, config.projection_hidden_dim, config.projection_out_dim
        )
        
        # Initialize target network with exact online network weights at step 0
        self.target_encoder.load_state_dict(self.online_encoder.state_dict())
        self.target_projector.load_state_dict(self.online_projector.state_dict())
        
        # Explicitly disable gradient tracking for the entire target network.
        # It is updated purely via EMA, not backpropagation.
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False
            
        logger.info("✅ [SSL] BYOL model initialized with backbone: %s (embed_dim: %d)", config.backbone, embed_dim)

    @torch.no_grad()
    def update_target_network(self) -> None:
        """
        Updates the parameters of the Target Network using an Exponential Moving Average (EMA) 
        of the Online Network's current parameters.
        
        Formula: θ_target = (m * θ_target) + ((1 - m) * θ_online)
        Where `m` is the target momentum.
        """
        m = self.config.target_momentum
        for online_param, target_param in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            target_param.data = target_param.data * m + online_param.data * (1. - m)
            
        for online_param, target_param in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            target_param.data = target_param.data * m + online_param.data * (1. - m)
            
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass calculating the online predictions and target projections for a pair of augmented views.
        Note: The actual loss calculation (Mean Squared Error between normalized q and z) is handled 
        externally in the training loop.
        
        Args:
            x1 (torch.Tensor): First augmented view Tensor of shape [B, C, H, W]
            x2 (torch.Tensor): Second augmented view Tensor of shape [B, C, H, W]
            
        Returns:
            tuple:
                - q1 (torch.Tensor): Online prediction for x1.
                - q2 (torch.Tensor): Online prediction for x2.
                - z1 (torch.Tensor): Target projection for x1 (detached from graph).
                - z2 (torch.Tensor): Target projection for x2 (detached from graph).
        """
        # Online network predictions (requires gradients)
        q1 = self.online_predictor(self.online_projector(self.online_encoder(x1)))
        q2 = self.online_predictor(self.online_projector(self.online_encoder(x2)))
        
        # Target network projections (strictly no gradients)
        with torch.no_grad():
            z1 = self.target_projector(self.target_encoder(x1))
            z2 = self.target_projector(self.target_encoder(x2))
            
        return q1, q2, z1.detach(), z2.detach()
