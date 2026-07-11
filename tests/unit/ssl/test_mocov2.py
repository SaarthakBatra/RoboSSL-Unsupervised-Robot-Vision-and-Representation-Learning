import pytest
import torch
import torch.nn as nn
from modules.ssl.mocov2 import MoCoV2, MoCoV2Config

def test_mocov2_initialization():
    """Verify MoCoV2 initializes correctly with projection head shapes."""
    config = MoCoV2Config(queue_size=32)
    model = MoCoV2(config)
    
    # Check that projection heads exist and have correct shapes
    assert isinstance(model.head_q, nn.Sequential)
    assert isinstance(model.head_k, nn.Sequential)
    
    # Backbone embed dim is 512 for resnet18
    # Projection head: Linear(512, 128) -> ReLU -> Linear(128, 128)
    assert model.head_q[0].in_features == 512
    assert model.head_q[0].out_features == 128
    assert model.head_q[2].in_features == 128
    assert model.head_q[2].out_features == 128
    
    # Check queue shape
    assert model.queue.shape == (128, 32)
    assert model.queue_ptr.item() == 0

def test_mocov2_forward():
    """Verify the forward pass and EMA updates."""
    config = MoCoV2Config(queue_size=32, batch_size=4)
    model = MoCoV2(config)
    
    im_q = torch.randn(4, 3, 224, 224)
    im_k = torch.randn(4, 3, 224, 224)
    
    # Record original key encoder weights
    # Try to find a parameter that requires gradients in the backbone
    param_name, orig_k_weight = next(iter(model.encoder_k.named_parameters()))
    orig_k_weight = orig_k_weight.clone()
    
    # Dummy gradient update on query encoder to test EMA
    model.train()
    logits, labels = model(im_q, im_k)
    
    assert logits.shape == (4, 1 + 32) # (N, 1+K)
    assert labels.shape == (4,)
    
    # Optimize query encoder slightly
    loss = nn.CrossEntropyLoss()(logits, labels)
    loss.backward()
    
    with torch.no_grad():
        # Update the corresponding parameter in the query encoder with a large step
        param_q = dict(model.encoder_q.named_parameters())[param_name]
        param_q.data += 1.0
    
    # Forward pass again to trigger EMA update
    model(im_q, im_k)
    
    # Check if EMA update happened on key encoder
    new_k_weight = dict(model.encoder_k.named_parameters())[param_name]
    assert not torch.allclose(orig_k_weight, new_k_weight, atol=1e-6), "Key encoder should be updated via EMA."
    
    # Check queue pointer updated
    assert model.queue_ptr.item() == 8 % 32
