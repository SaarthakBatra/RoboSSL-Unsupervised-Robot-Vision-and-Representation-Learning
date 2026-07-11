import pytest
import torch
from modules.ssl.byol import BYOL, BYOLConfig

def test_byol_initialization():
    """Verify BYOL model initializes and heads have correct shapes."""
    config = BYOLConfig(backbone="resnet18")
    model = BYOL(config)
    
    x1 = torch.randn(2, 3, 224, 224)
    x2 = torch.randn(2, 3, 224, 224)
    
    with torch.no_grad():
        q1, q2, z1, z2 = model(x1, x2)
        
    assert q1.shape == (2, 256), f"Expected q1 shape (2, 256), got {q1.shape}"
    assert z1.shape == (2, 256), f"Expected z1 shape (2, 256), got {z1.shape}"

def test_byol_target_update():
    """Verify that EMA target network update modifies target weights."""
    config = BYOLConfig(backbone="resnet18", target_momentum=0.9)
    model = BYOL(config)
    
    # Capture original target weights
    orig_target_weights = next(model.target_encoder.parameters()).data.clone()
    
    # Modify online weights slightly to simulate a training step
    for param in model.online_encoder.parameters():
        param.data += 1.0
        
    model.update_target_network()
    
    new_target_weights = next(model.target_encoder.parameters()).data
    
    # Check that weights moved towards the online network
    diff = (new_target_weights - orig_target_weights).abs().mean().item()
    assert diff > 0, "Target network weights did not update after EMA step."
