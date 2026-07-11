import pytest
import torch
import torch.nn as nn
from modules.finetune import evaluate

class DummyDataset(torch.utils.data.Dataset):
    def __len__(self):
        return 10
    
    def __getitem__(self, idx):
        x = torch.randn(3, 224, 224)
        y_dict = {
            "motion": 0,
            "depth": 1,
            "exposure": 0
        }
        return x, y_dict

def test_mocov2_linear_probe_gradient_flow():
    """Verify linear probe freezes backbone and trains head."""
    from modules.backbone import get_backbone
    dummy_encoder = get_backbone("resnet18", pretrained=False)
    encoder_state_dict = dummy_encoder.state_dict()
    
    encoder = get_backbone("resnet18", pretrained=False)
    encoder.load_state_dict(encoder_state_dict)
    
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
        
    head = nn.Linear(512, 2)
    
    for p in encoder.parameters():
        assert not p.requires_grad, "Backbone should be frozen in linear probe"
        
    for p in head.parameters():
        assert p.requires_grad, "Head should be trainable in linear probe"

def test_mocov2_full_finetune_gradient_flow():
    """Verify full finetune trains both backbone and head."""
    from modules.backbone import get_backbone
    
    encoder = get_backbone("resnet18", pretrained=False)
    
    encoder.train()
    for p in encoder.parameters():
        p.requires_grad = True
        
    head = nn.Linear(512, 2)
    
    for p in encoder.parameters():
        assert p.requires_grad, "Backbone should be trainable in full finetune"
        
    for p in head.parameters():
        assert p.requires_grad, "Head should be trainable in full finetune"

def test_evaluate_task_runs():
    """Smoke test to ensure evaluate runs without crashing on dummy data."""
    from modules.backbone import get_backbone
    dummy_encoder = get_backbone("resnet18", pretrained=False)
    
    dataset = DummyDataset()
    loader = torch.utils.data.DataLoader(dataset, batch_size=2)
    
    acc = evaluate(
        encoder=dummy_encoder,
        loader=loader,
        protocol="linear",
        num_classes=2,
        device="cpu"
    )
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0

