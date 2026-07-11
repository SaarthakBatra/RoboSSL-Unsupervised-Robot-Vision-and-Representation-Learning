import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..')))
from scripts.evaluate_byol import evaluate

class DummyEncoder(nn.Module):
    def __init__(self, embed_dim=512):
        super().__init__()
        self.embed_dim = embed_dim
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 1, 1),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(16, embed_dim)
        )
        
    def forward(self, x):
        return self.net(x)

def get_dummy_dataloader(num_samples=16, batch_size=4):
    inputs = torch.randn(num_samples, 3, 224, 224)
    # create dict targets
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, inputs):
            self.inputs = inputs
            self.targets = {
                "motion": torch.randint(0, 5, (num_samples,)),
                "depth": torch.randint(0, 3, (num_samples,)),
                "exposure": torch.randint(0, 2, (num_samples,))
            }
            
        def __len__(self):
            return len(self.inputs)
            
        def __getitem__(self, idx):
            return self.inputs[idx], {k: v[idx] for k, v in self.targets.items()}
            
    dataset = DummyDataset(inputs)
    return DataLoader(dataset, batch_size=batch_size)

def test_evaluate_byol_linear_probe():
    encoder = DummyEncoder(embed_dim=128)
    train_loader = get_dummy_dataloader()
    val_loader = get_dummy_dataloader()
    
    # Test linear probe runs without error
    acc = evaluate(encoder, train_loader, val_loader, protocol="linear", task="motion")
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0
    
    # Check that encoder weights did not update
    original_weights = encoder.net[-1].weight.clone()
    acc = evaluate(encoder, train_loader, val_loader, protocol="linear", task="depth")
    assert torch.equal(encoder.net[-1].weight, original_weights)

def test_evaluate_byol_finetune():
    encoder = DummyEncoder(embed_dim=128)
    train_loader = get_dummy_dataloader()
    val_loader = get_dummy_dataloader()
    
    # Test full finetune runs without error
    acc = evaluate(encoder, train_loader, val_loader, protocol="finetune", task="exposure")
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0
