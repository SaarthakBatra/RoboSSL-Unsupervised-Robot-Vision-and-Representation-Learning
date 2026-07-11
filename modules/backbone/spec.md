---
module_id: backbone
phase: 0
status: complete
depends_on: []
agent_tier: development
---

# Specification — Backbone

> **Owner:** Phase 0 Orchestrator / Backbone Dev Agent
> **Status:** IN_PROGRESS
> **Description:** This module provides the shared base encoder trunk (backbone) used by all subsequent phases (data, ssl, finetune, visualization, metrics). It extracts features from input images without any projection heads.

---

## 1. Inputs

Document all inputs this module consumes (e.g. tensors, CSV rows, directories, configurations):
- **Input Name:** Images as Tensors, shape `[B, 3, 224, 224]`, sourced from the data loader.

---

## 2. Outputs

Document all outputs this module produces:
- **Output Name:** Feature embeddings as Tensors. For ResNet-18, shape `[B, 512]`. For ViT-Tiny, shape `[B, 192]`.

---

## 3. Interface Contract

Define the exact python imports, function signatures, and properties exported by this module:

```python
# Exact import syntax
from modules.backbone import get_backbone

# Signature
def get_backbone(name: str, pretrained: bool = False) -> torch.nn.Module:
    """Return a backbone encoder without a projection head.

    Args:
        name: Architecture name. One of 'resnet18', 'vit_tiny'.
        pretrained: If True, load ImageNet-pretrained weights.

    Returns:
        nn.Module where forward(x) -> Tensor[B, embed_dim].
        The module MUST export an `embed_dim` attribute (512 for resnet18, 192 for vit_tiny).

    Raises:
        ValueError: If name is not a supported architecture.
    """
    pass
```

---

## 4. Configuration

Define all hyperparameters, path constants, and settings as a typed dataclass:

```python
from dataclasses import dataclass

@dataclass
class BackboneConfig:
    name: str = "resnet18"  # 'resnet18' or 'vit_tiny'
    pretrained: bool = False
```

---

## 5. Error Registry

*This section is updated progressively by developer agents as issues are encountered.*

| Error Code / Symptom | Root Cause | Resolution / Workaround |
|---|---|---|
| | | |

---

## 6. Decisions Log

*This section is append-only. Never delete or edit historical choices.*

### [2026-07-07] Define Backbone Interface
- **Options:** Include projection heads in backbone | Export trunk only
- **Chosen:** Export trunk only
- **Reason:** Each SSL method owns its own unique projection head architecture.
- **Impact:** SSL methods must implement and attach their own projection heads before training.

### [2026-07-08] ViT-Tiny Mapping
- **Options:** General vit_tiny string | Exact timm model string
- **Chosen:** Exact timm model string (`vit_tiny_patch16_224`)
- **Reason:** `timm` contains multiple variations. `vit_tiny_patch16_224` provides the precise 192-dim output required by the architecture rules.
- **Impact:** Devs must strictly map `"vit_tiny"` to `"vit_tiny_patch16_224"`.

### [2026-07-08] Global Error Handling Alignment
- **Options:** Raise ValueError for invalid backbones | Return None and log error
- **Chosen:** Return None and log error
- **Reason:** Conforms to strict global standard: "Every failable function must use this pattern... safe fallback — never re-raise".
- **Impact:** Unit tests must assert `None` rather than expecting `ValueError`.

---

## 7. Usage Examples

Provide simple copy-pasteable snippets demonstrating how another module loads and uses this module's functions:

```python
import torch
from modules.backbone import get_backbone

# Load ResNet-18 without pre-trained weights
backbone = get_backbone("resnet18", pretrained=False)
embed_dim = backbone.embed_dim  # 512

# Dummy input
x = torch.randn(2, 3, 224, 224)
features = backbone(x)
print(features.shape)  # torch.Size([2, 512])
```
