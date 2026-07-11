# Backbone Module Implementation Plan

This plan details how the Backbone Module (Phase 0) will be implemented to provide ResNet-18 and ViT-Tiny encoders without projection heads.

## Proposed Changes

### 1. `modules/backbone/config.py`
We will create a `BackboneConfig` dataclass to hold the configuration as required by the spec. This acts as a centralized place to store default parameters.

```python
from dataclasses import dataclass

@dataclass
class BackboneConfig:
    name: str = "resnet18"
    pretrained: bool = False
```

### 2. `modules/backbone/core.py`
We will implement the `get_backbone` function using the `timm` library. 
To resolve the ambiguity around `"vit_tiny"`, we will map it directly to `vit_tiny_patch16_224`. 

Using `num_classes=0` in `timm` removes the final classification layer, ensuring the model outputs the raw feature embeddings instead of logits. We will also dynamically assign `embed_dim` to the model so downstream modules can reliably access it.

```python
import logging
import timm
import torch.nn as nn

logger = logging.getLogger(__name__)

def get_backbone(name: str, pretrained: bool = False) -> nn.Module:
    """Return a backbone encoder without a projection head.
    
    Args:
        name: Architecture name. One of 'resnet18', 'vit_tiny'.
        pretrained: If True, load ImageNet-pretrained weights.
        
    Returns:
        nn.Module where forward(x) -> Tensor[B, embed_dim].
        The module exports an `embed_dim` attribute (512 for resnet18, 192 for vit_tiny).
    """
    logger.info("🔄 [Backbone] get_backbone: Starting initialization for %s...", name)
    try:
        timm_names = {
            "resnet18": "resnet18",
            "vit_tiny": "vit_tiny_patch16_224"
        }
        
        if name not in timm_names:
            raise ValueError(f"Architecture '{name}' is not supported. Choose 'resnet18' or 'vit_tiny'.")
            
        # num_classes=0 removes the classification head
        model = timm.create_model(timm_names[name], pretrained=pretrained, num_classes=0)
        
        # timm natively stores the feature dimension in `num_features`
        model.embed_dim = model.num_features 
        
        logger.info("✅ [Backbone] get_backbone: Done.")
        return model
    except Exception as e:
        logger.error("❌ [Backbone] get_backbone: Failed — %s", e, exc_info=True)
        return None # As per error handling rules
```

### 3. `modules/backbone/__init__.py`
We will expose only the public interfaces to honor the import contracts.
```python
from .config import BackboneConfig
from .core import get_backbone
```

### 4. `tests/unit/backbone/test_backbone.py`
We will write standard `pytest` cases to verify:
- `get_backbone("resnet18")` outputs `(B, 512)` and has `embed_dim == 512`.
- `get_backbone("vit_tiny")` outputs `(B, 192)` and has `embed_dim == 192`.
- Invalid names raise expected `ValueErrors`.
- The outputs have finite values.

### 5. `notebooks/00_backbone_demo.ipynb`
We will create a demonstration Jupyter notebook adhering to the `set_seed` and logging rules, providing visual validation that the outputs are correct.

---

## Real Use Examples

If another module (like Phase 2 SSL for BYOL or SimCLR) needs to extract features from an image to pass into a projection head, it will interact with the module like this:

```python
import torch
from modules.backbone import get_backbone

# 1. Initialize the ViT-Tiny backbone
backbone = get_backbone(name="vit_tiny", pretrained=False)

# 2. Downstream modules can easily read the feature dimensions
# This allows them to automatically build their own projection heads!
print(f"Embedding dimension: {backbone.embed_dim}") 
# Output: 192

# 3. Create dummy image tensor (Batch size: 2, Channels: 3, Image: 224x224)
x = torch.randn(2, 3, 224, 224)

# 4. Extract features
features = backbone(x)
print(f"Features shape: {features.shape}") 
# Output: torch.Size([2, 192])
```
For `"resnet18"`, the workflow is identical, but `embed_dim` will be `512`, and the feature shape will be `[2, 512]`.

---

## Verification Plan

### Automated Tests
- Run `pytest tests/unit/backbone/ -v` to ensure output shapes and constraints are met.

### Manual Verification
- Append the implementation events to `logs/phase-0.log.md` and `modules/backbone/spec.md` (Decisions Log).
- Generate the session report.

## User Review Required

Does this detailed plan, along with the concrete `timm` handling and usage examples, clarify the approach? 
I am highly confident in this design and ready to execute. Let me know if you approve or if you'd like to adjust the ViT variant.
