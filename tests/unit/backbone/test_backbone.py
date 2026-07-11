import pytest
import torch

from modules.backbone import get_backbone

def test_resnet18_output_shape() -> None:
    """Verify ResNet-18 returns correct feature dimensions."""
    model = get_backbone("resnet18")
    assert model is not None
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 512), f"Expected shape (2, 512), got {out.shape}"


def test_vit_tiny_output_shape() -> None:
    """Verify ViT-Tiny returns correct feature dimensions."""
    model = get_backbone("vit_tiny")
    assert model is not None
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 192), f"Expected shape (2, 192), got {out.shape}"


def test_invalid_backbone_returns_none() -> None:
    """Verify invalid backbone name returns None instead of raising an error (per global rules)."""
    model = get_backbone("invalid_model")
    assert model is None


def test_backbone_embed_dim_attribute() -> None:
    """Verify the embed_dim attribute matches expected feature dimensions."""
    resnet = get_backbone("resnet18")
    assert resnet is not None
    assert resnet.embed_dim == 512

    vit = get_backbone("vit_tiny")
    assert vit is not None
    assert vit.embed_dim == 192


def test_outputs_are_finite() -> None:
    """Verify that model outputs do not contain NaN or Inf values."""
    resnet = get_backbone("resnet18")
    assert resnet is not None
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = resnet(x)
    assert torch.isfinite(out).all(), "ResNet-18 outputs contain non-finite values (NaN/Inf)"

    vit = get_backbone("vit_tiny")
    assert vit is not None
    with torch.no_grad():
        out = vit(x)
    assert torch.isfinite(out).all(), "ViT-Tiny outputs contain non-finite values (NaN/Inf)"
