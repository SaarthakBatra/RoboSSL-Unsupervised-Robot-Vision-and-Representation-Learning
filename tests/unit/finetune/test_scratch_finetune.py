import pytest
import torch
import torch.nn as nn
from modules.backbone import get_backbone

def test_scratch_backbone_frozen_for_linear_probe():
    """Verify that backbone parameters can be properly frozen for linear probe."""
    model = get_backbone("resnet18", pretrained=False)
    
    # Freeze parameters
    for p in model.parameters():
        p.requires_grad = False
        
    for p in model.parameters():
        assert p.requires_grad == False, "All backbone parameters must be frozen."
        
def test_scratch_forward_pass_dimensions():
    """Verify the output dimensions of the random backbone + linear head."""
    model = get_backbone("resnet18", pretrained=False)
    head = nn.Linear(model.embed_dim, 3)
    
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        features = model(x)
        logits = head(features)
        
    assert features.shape == (2, 512), f"Expected features shape (2, 512), got {features.shape}"
    assert logits.shape == (2, 3), f"Expected logits shape (2, 3), got {logits.shape}"
