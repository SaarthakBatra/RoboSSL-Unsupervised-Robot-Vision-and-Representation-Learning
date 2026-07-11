"""
MoCo v2 (Momentum Contrast) Module.

This module implements the MoCo v2 architecture using a ResNet-18 backbone.
MoCo v2 improves upon SimCLR by decoupling the negative sample batch size from the 
hardware-limited training batch size. It achieves this by maintaining a large, 
continuous memory queue of negative representations.

Key components:
1. Query Encoder: Trained via standard backpropagation to extract representations for current batch views.
2. Key Encoder (EMA): A slow-moving average of the Query Encoder. It does not receive gradients.
3. Memory Queue: A FIFO queue storing historical key representations to serve as negative samples.
"""

from dataclasses import dataclass
import copy
import torch
import torch.nn as nn
from modules.backbone import get_backbone

@dataclass
class MoCoV2Config:
    """
    Configuration parameters for MoCo v2 pretraining.
    
    Attributes:
        batch_size (int): Number of image pairs per batch.
        learning_rate (float): Base learning rate for the optimizer.
        temperature (float): The temperature parameter (tau) for the InfoNCE loss.
        epochs (int): Number of pretraining epochs.
        queue_size (int): The size of the negative memory queue (must be divisible by batch_size).
        momentum (float): The exponential moving average (EMA) momentum coefficient for updating the key encoder.
        backbone (str): Identifier for the base encoder architecture (e.g., "resnet18").
    """
    batch_size: int = 128
    learning_rate: float = 3e-4
    temperature: float = 0.07
    epochs: int = 100
    queue_size: int = 512
    momentum: float = 0.999
    backbone: str = "resnet18"

class MoCoV2(nn.Module):
    """
    MoCo v2 architectural wrapper utilizing a slow-moving Key Encoder and a Memory Queue.
    
    Args:
        config (MoCoV2Config): Configuration object containing architecture and queue parameters.
    """
    def __init__(self, config: MoCoV2Config):
        super().__init__()
        self.config = config
        
        # ----- Query Encoder (q) -----
        # This branch processes the first augmented view (x_q) and actively receives gradients.
        self.encoder_q = get_backbone(config.backbone, pretrained=False)
        embed_dim = self.encoder_q.embed_dim
        self.head_q = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )
        
        # ----- Key Encoder (k) -----
        # This branch processes the second augmented view (x_k). It is strictly a slow-moving 
        # average of the Query Encoder and NEVER receives gradients. This stability is required 
        # because the memory queue contains representations from past batches; if the encoder 
        # changed rapidly, the older queue features would be fundamentally incompatible.
        self.encoder_k = get_backbone(config.backbone, pretrained=False)
        self.head_k = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128)
        )
        
        # Initialize the key encoder to match the query encoder exactly at step 0,
        # and explicitly disable gradient tracking for all its parameters.
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False
            
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data.copy_(param_q.data)
            param_k.requires_grad = False

        # ----- Memory Queue -----
        # A persistent First-In-First-Out (FIFO) buffer that stores historical keys.
        # It is registered as a buffer so it saves with the model state_dict but is not trained.
        self.register_buffer("queue", torch.randn(128, config.queue_size))
        self.queue = nn.functional.normalize(self.queue, dim=0) # Must be L2 normalized
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        Updates the parameters of the Key Encoder using an Exponential Moving Average (EMA) 
        of the Query Encoder's current parameters.
        
        Formula: θ_k = (m * θ_k) + ((1 - m) * θ_q)
        Where `m` is the momentum (typically 0.999 to ensure very slow, stable updates).
        """
        m = self.config.momentum
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1. - m)
            
        for param_q, param_k in zip(self.head_q.parameters(), self.head_k.parameters()):
            param_k.data = param_k.data * m + param_q.data * (1. - m)
            
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """
        Updates the momentum queue by replacing the oldest representations with the 
        newest batch of keys. Operates as a circular buffer.
        
        Args:
            keys (torch.Tensor): The new batch of key representations of shape (B, 128).
        """
        batch_size = keys.shape[0]
        ptr = int(self.queue_ptr)
        
        # Handle cases where the batch wraps around the end of the circular buffer
        if ptr + batch_size <= self.config.queue_size:
            self.queue[:, ptr:ptr + batch_size] = keys.T
            ptr = (ptr + batch_size) % self.config.queue_size
        else:
            remaining = self.config.queue_size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            self.queue[:, :batch_size - remaining] = keys[remaining:].T
            ptr = batch_size - remaining
            
        self.queue_ptr[0] = ptr

    def forward(self, im_q, im_k):
        """
        Forward pass calculating the InfoNCE contrastive logits.
        
        Args:
            im_q (torch.Tensor): A batch of query images (View 1).
            im_k (torch.Tensor): A batch of key images (View 2).
            
        Returns:
            tuple:
                - logits (torch.Tensor): The N x (1+K) tensor of similarity logits.
                - labels (torch.Tensor): The ground truth labels (always 0, representing the positive pair).
        """
        # compute query features and L2 normalize
        q = self.head_q(self.encoder_q(im_q))  # [B, 128]
        q = nn.functional.normalize(q, dim=1)
        
        # compute key features (no gradients)
        with torch.no_grad():
            # Update the slow-moving key encoder weights BEFORE passing the images
            self._momentum_update_key_encoder()
            
            # Extract and L2 normalize the key features
            k = self.head_k(self.encoder_k(im_k))  # [B, 128]
            k = nn.functional.normalize(k, dim=1)
            
        # compute logits using Einstein Summation
        # positive logits: calculate cosine similarity between paired queries and keys
        # Result shape: [Batch_Size, 1]
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # negative logits: calculate cosine similarity between queries and ALL queue elements
        # Result shape: [Batch_Size, Queue_Size]
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.clone().detach()])
        
        # Concatenate positive and negative logits: [Batch_Size, 1 + Queue_Size]
        logits = torch.cat([l_pos, l_neg], dim=1)
        
        # Apply temperature scaling
        logits /= self.config.temperature
        
        # InfoNCE poses contrastive learning as a classification problem. 
        # The "correct" class is always index 0 (the positive key we just concatenated at the front).
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(logits.device)
        
        # Update the memory queue with the new keys for the next batch
        self._dequeue_and_enqueue(k)
        
        return logits, labels
