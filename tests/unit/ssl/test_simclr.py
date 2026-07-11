import pytest
import torch
from modules.ssl.simclr import SimCLR, SimCLRConfig

def test_simclr_output_shape():
    """Verify SimCLR returns correct feature dimensions."""
    config = SimCLRConfig(backbone="resnet18", projection_dim=128)
    model = SimCLR(config)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 128), f"Expected shape (2, 128), got {out.shape}"

def test_simclr_vit_tiny_output_shape():
    """Verify SimCLR works with vit_tiny as well."""
    config = SimCLRConfig(backbone="vit_tiny", projection_dim=128)
    model = SimCLR(config)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 128), f"Expected shape (2, 128), got {out.shape}"
