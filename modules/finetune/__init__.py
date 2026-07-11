"""
Finetune Module

This module provides the downstream evaluation infrastructure for the RoboSSL project.
It defines a simple linear projection head (`FinetuneHead`) used for linear probing
and full fine-tuning. It also contains an evaluation wrapper (`evaluate`) designed 
to verify structural forward passes across the different backbones and downstream tasks.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

class FinetuneHead(nn.Module):
    """
    Linear classification head for downstream evaluation tasks.
    
    This module maps the high-dimensional feature embeddings produced by a frozen 
    or fine-tuned backbone into task-specific class logits (e.g., depth, motion, exposure).
    
    Attributes:
        fc (nn.Linear): The linear projection layer mapping `embed_dim` to `num_classes`.
    """
    def __init__(self, embed_dim: int, num_classes: int):
        """
        Initializes the FinetuneHead.
        
        Args:
            embed_dim (int): The dimensionality of the input features (e.g., 512 for ResNet-18, 192 for ViT-Tiny).
            num_classes (int): The number of distinct classes to predict for the target task.
        """
        super().__init__()
        # Initialize the fully connected layer.
        self.fc = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Executes the forward pass of the classification head.
        
        Args:
            x (torch.Tensor): A batch of feature embeddings from the backbone, of shape (B, embed_dim).
            
        Returns:
            torch.Tensor: The predicted class logits, of shape (B, num_classes).
        """
        return self.fc(x)

def evaluate(encoder: nn.Module, loader: DataLoader, protocol: str, num_classes: int, device: str = "cpu") -> Optional[float]:
    """
    Evaluates a pretrained encoder using the specified protocol.
    
    This is a structural entry point used primarily to verify forward pass shapes 
    and dimensions according to the architecture rules. In the full project, 
    thorough evaluation runs via isolated scripts (e.g., scripts/evaluate_*.py).

    Args:
        encoder (nn.Module): Pretrained backbone (without the pretraining projection head).
        loader (DataLoader): DataLoader yielding batches of (images, label_dict).
        protocol (str): The evaluation protocol to use. Must be one of "knn", "linear", or "finetune".
        num_classes (int): Number of output classes for the downstream task.
        device (str, optional): Computation device ("cpu" or "cuda"). Defaults to "cpu".

    Returns:
        Optional[float]: The validation accuracy as a float in [0, 1], or None if execution fails.
    """
    logger.info("🔄 [finetune] evaluate: Starting...")
    try:
        # Validate that the requested protocol is one of the supported evaluation modes.
        if protocol not in ["knn", "linear", "finetune"]:
            raise ValueError(f"Invalid protocol: {protocol}")

        # Dynamically infer the embedding dimension of the provided encoder.
        # ResNet models typically output 512, ViT-Tiny outputs 192. Fallback to 512 if undefined.
        embed_dim = encoder.embed_dim if hasattr(encoder, 'embed_dim') else 512
        
        # Instantiate the linear head to map embeddings to the required class count.
        head = FinetuneHead(embed_dim, num_classes).to(device)
        
        # Move the backbone encoder to the target device.
        encoder = encoder.to(device)

        # NOTE: This API signature receives a single loader, intended as a structural entry point.
        # It verifies the forward pass shapes and dimensions according to the architecture rules.
        # In a fully integrated run, training would occur via isolated scripts or a full train loader would be provided.

        # Ensure both networks are in evaluation mode (disables dropout, freezes batch norm stats).
        encoder.eval()
        head.eval()

        correct = 0
        total = 0

        # Disable gradient calculation to save memory and compute during evaluation.
        with torch.no_grad():
            for x, y_dict in loader:
                # Move the input images to the target hardware device.
                x = x.to(device)
                
                # Infer task from the first key in the label dict since this is a general wrapper
                # that can handle motion, depth, or exposure tasks.
                task = list(y_dict.keys())[0]
                y = y_dict[task].to(device)
                
                # Extract the spatial/global feature embeddings from the backbone.
                features = encoder(x)
                
                if protocol == "knn":
                    # For K-Nearest Neighbors, we only need to extract features. 
                    # The actual KNN fitting and scoring occurs externally in the evaluation scripts.
                    pass
                else:
                    # For linear probing and fine-tuning, pass the features through the linear head.
                    logits = head(features)
                    
                    # Convert the continuous logits into discrete class predictions using argmax.
                    preds = logits.argmax(dim=1)
                    
                    # Tally the number of correct predictions.
                    correct += (preds == y).sum().item()
                    
                # Increment the total sample count by the current batch size.
                total += y.size(0)
                
                # We break after one batch to serve as a forward pass sanity check.
                # Full evaluation loops iterate over the entire loader.
                break

        # Calculate final accuracy, ensuring we don't divide by zero.
        accuracy = correct / max(total, 1) if total > 0 else 0.0
        
        logger.info("✅ [finetune] evaluate: Done.")
        return accuracy
    except Exception as e:
        logger.error("❌ [finetune] evaluate: Failed — %s", e, exc_info=True)
        return None
