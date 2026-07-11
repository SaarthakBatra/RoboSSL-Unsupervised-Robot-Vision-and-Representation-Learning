import pytest
import torch
import torch.nn as nn
from torch.optim import Adam

def test_simclr_linear_probe_gradient_flow():
    """Verify linear probe only updates the head, not the backbone."""
    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 16
            self.net = nn.Linear(10, 16)
        def forward(self, x):
            return self.net(x)
            
    encoder = DummyEncoder()
    
    # Mocking protocol="linear" logic
    encoder.eval()
    for param in encoder.parameters():
        param.requires_grad = False
        
    head = nn.Linear(encoder.embed_dim, 2)
    optimizer = Adam(head.parameters(), lr=1e-3)
    
    x = torch.randn(2, 10)
    y = torch.tensor([0, 1])
    
    features = encoder(x)
    logits = head(features)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    
    # Assert backbone has no gradients
    for param in encoder.parameters():
        assert param.grad is None
        
    # Assert head has gradients
    for param in head.parameters():
        assert param.grad is not None

def test_simclr_finetune_gradient_flow():
    """Verify finetune updates both the head and the backbone."""
    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_dim = 16
            self.net = nn.Linear(10, 16)
        def forward(self, x):
            return self.net(x)
            
    encoder = DummyEncoder()
    
    # Mocking protocol="finetune" logic
    encoder.train()
    for param in encoder.parameters():
        param.requires_grad = True
        
    head = nn.Linear(encoder.embed_dim, 2)
    optimizer = Adam([
        {'params': encoder.parameters(), 'lr': 1e-4},
        {'params': head.parameters(), 'lr': 1e-3}
    ])
    
    x = torch.randn(2, 10)
    y = torch.tensor([0, 1])
    
    features = encoder(x)
    logits = head(features)
    loss = nn.CrossEntropyLoss()(logits, y)
    loss.backward()
    
    # Assert backbone has gradients
    for param in encoder.parameters():
        assert param.grad is not None
        
    # Assert head has gradients
    for param in head.parameters():
        assert param.grad is not None
