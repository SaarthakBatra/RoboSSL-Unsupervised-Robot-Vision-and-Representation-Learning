"""
SSL (Self-Supervised Learning) Module Initialization.

Provides the factory interface to retrieve the pretrained base backbone (encoder) 
from any saved SSL checkpoint (SimCLR, MoCo v2, or BYOL). The projection/prediction 
heads are discarded here, as downstream evaluation only requires the backbone features.
"""

import torch
from modules.backbone import get_backbone

def get_encoder(method: str, checkpoint_path: str) -> torch.nn.Module:
    """
    Return the pretrained backbone (encoder trunk only, no projection head)
    loaded with the weights from the specified SSL checkpoint.
    
    This function bridges the gap between pretraining (Phase 2) and 
    downstream evaluation (Phase 3/4).
    
    Args:
        method (str): The SSL method used ("simclr", "mocov2", or "byol"). 
                      Currently unused logically, but retained to satisfy the interface.
        checkpoint_path (str): Absolute or relative path to the `.pt` checkpoint file.
        
    Returns:
        nn.Module: The pretrained backbone network, ready for feature extraction 
                   or downstream fine-tuning.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    # Extract config to determine the backbone architecture dynamically
    config_dict = checkpoint.get("config", {})
    backbone_name = config_dict.get("backbone", None)
    
    # Fallback heuristic to infer architecture from the checkpoint filename 
    # if the config dictionary is missing or incomplete.
    if backbone_name is None:
        if "vit_tiny" in checkpoint_path:
            backbone_name = "vit_tiny"
        else:
            backbone_name = "resnet18"
    
    # Initialize the base, untrained backbone architecture (from Phase 0)
    encoder = get_backbone(backbone_name, pretrained=False)
    
    # Load the learned state dict. 
    # Note: Phase 2 specifically strips the projection heads and saves ONLY 
    # the base backbone state dict to the 'backbone_state_dict' key.
    encoder.load_state_dict(checkpoint["backbone_state_dict"])
    
    return encoder
