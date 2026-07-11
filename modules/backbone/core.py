"""Core implementation of the Backbone feature extractor.

This file wraps the `timm` library to provide a standardized API for retrieving 
vision models stripped of their classification heads.
"""
import logging
from typing import Optional

import timm
import torch.nn as nn

logger = logging.getLogger(__name__)

def get_backbone(name: str, pretrained: bool = False) -> Optional[nn.Module]:
    """Return a backbone encoder without a classification head.

    This function utilizes the `timm` (PyTorch Image Models) library to instantiate
    standardized architectures. It automatically strips the final fully-connected 
    layers so the model outputs raw feature embeddings suitable for contrastive 
    projection heads (e.g., SimCLR, BYOL).

    Args:
        name: Architecture name. One of 'resnet18', 'vit_tiny'.
        pretrained: If True, load ImageNet-pretrained weights.

    Returns:
        nn.Module where forward(x) -> Tensor[B, embed_dim], or None on failure.
        The returned module contains an `embed_dim` attribute representing output features.

    Raises:
        ValueError: If name is not a supported architecture.
    """
    logger.info("🔄 [Backbone] get_backbone: Starting for model=%s, pretrained=%s...", name, pretrained)
    try:
        # Dictionary mapping our internal names to exact timm model registry names.
        # This abstraction layer prevents our downstream code from breaking if 
        # timm updates their naming conventions in future versions.
        timm_names = {
            "resnet18": "resnet18",
            "vit_tiny": "vit_tiny_patch16_224"
        }

        # Validate the requested architecture. We enforce strict checking here
        # to fail fast before allocating GPU memory for an incorrect model.
        if name not in timm_names:
            raise ValueError(f"Architecture '{name}' is not supported. Choose 'resnet18' or 'vit_tiny'.")

        timm_model_name = timm_names[name]
        
        # Instantiate the model via timm.
        # num_classes=0 is a crucial parameter: it removes the final linear classification 
        # layer and replaces it with an Identity layer, returning pooled feature vectors instead of logits.
        model = timm.create_model(timm_model_name, pretrained=pretrained, num_classes=0)
        
        # timm stores the dimension of the pooling output in the `num_features` attribute.
        # We explicitly alias this to `embed_dim` because downstream SSL projection heads 
        # (like the MLP in SimCLR) need to dynamically size their input layers based on the backbone.
        model.embed_dim = model.num_features

        logger.info("✅ [Backbone] get_backbone: Done.")
        return model
    except Exception as e:
        # Using exc_info=True ensures the full stack trace is logged for debugging,
        # while returning None provides a safe fallback for the caller.
        logger.error("❌ [Backbone] get_backbone: Failed — %s", e, exc_info=True)
        return None

