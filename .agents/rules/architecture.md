---
trigger: model_decision
description: Module dependency DAG, import contracts, embedding dimensions, and cross-module boundaries.
---

# Architecture — ERIC Robotics

> Defines the module structure, dependencies, and public interfaces.
> Dev agents: read this to understand what you can import and what you must export.

---

## MODULE DEPENDENCY DAG

```
backbone (Phase 0)
    │
    ├──── data (Phase 1)
    │
    ├──── ssl (Phase 2)  ←── imports backbone + data
    │
    ├──── finetune (Phase 3)  ←── imports backbone + data + ssl
    │
    ├──── visualization (Phase 4a)  ←── imports backbone + ssl + finetune
    │
    └──── metrics (Phase 4b)  ←── imports backbone + ssl + finetune
```

**Rule:** A module may only import from modules listed as its dependencies above.
A Phase N module cannot import from Phase N+1 modules under any circumstance.

---

## EMBEDDING DIMENSIONS (Fixed — Do Not Change)

| Backbone | Output Dim | Used By |
|---|---|---|
| ResNet-18 | 512 | All 3 SSL methods + finetune (primary) |
| ViT-Tiny | 192 | Best SSL method only (ablation) |

Read the dimension from the model — never hardcode:

```python
backbone = get_backbone("resnet18")
embed_dim = backbone.embed_dim  # 512 — always read from model attribute
```

---

## PUBLIC INTERFACES (Import Contracts)

### `modules.backbone`
```python
from modules.backbone import get_backbone

# get_backbone(name: str, pretrained: bool = False) -> nn.Module
# name: "resnet18" | "vit_tiny"
# Returns: encoder trunk ONLY — no projection head attached
# backbone.embed_dim: int — output feature dimension (512 or 192)
model = get_backbone("resnet18", pretrained=False)
```

### `modules.data`
```python
from modules.data import get_dataloaders, TUMDataset, LabeledTUMDataset

# get_dataloaders(config: DataConfig) -> Tuple[DataLoader, DataLoader, DataLoader]
# Returns: (unlabeled_loader, labeled_train_loader, labeled_val_loader)
# Single-view batch: (x, y_dict) where x is shape [B, 3, 224, 224]
# and y_dict is a Dict[str, Tensor[B]] with keys "motion", "depth", "exposure"
# SSL augmented-pair batch: (x_i, x_j) of shape [B, 2, 3, 224, 224]
unlabeled, train_l, val_l = get_dataloaders(config)
```

### `modules.ssl`
```python
from modules.ssl import get_encoder

# get_encoder(method: str, checkpoint_path: str) -> nn.Module
# method: "simclr" | "mocov2" | "byol"
# Returns: backbone with trained weights — NO projection head
encoder = get_encoder("simclr", "checkpoints/simclr_resnet18_epoch_100.pt")
```

### `modules.finetune`
```python
from modules.finetune import evaluate

# evaluate(encoder: nn.Module, loader: DataLoader, protocol: str, task: str) -> float
# protocol: "knn" | "linear" | "finetune"
# task: "motion" | "depth" | "exposure"
# Returns: accuracy in [0.0, 1.0]
acc = evaluate(encoder, val_loader, protocol="knn", task="motion")
```

### `modules.visualization` and `modules.metrics`
Produce plots and CSVs only. No public API consumed by other modules.

---

## PROJECTION HEADS — OWNERSHIP RULE

Each SSL method owns its own projection head. The backbone never includes one.

```
modules/backbone/        → encoder trunk only (ResNet-18 or ViT-Tiny)
modules/ssl/simclr.py    → SimCLR projection head: Linear(512,2048) → ReLU → Linear(2048,128)
modules/ssl/mocov2.py    → MoCo v2 head + 4096-key momentum queue
modules/ssl/byol.py      → BYOL online + target heads + predictor
```

Checkpoints must save backbone weights separately from projection head weights so the finetune module can load just the encoder without the head.

---

## CHECKPOINT NAMING CONVENTION

```
checkpoints/
├── simclr_resnet18_epoch_100.pt
├── mocov2_resnet18_epoch_100.pt
├── byol_resnet18_epoch_100.pt
└── simclr_vit_tiny_epoch_100.pt    ← ablation only
```

Format: `<method>_<backbone>_epoch_<N>.pt`

Each checkpoint stores:
```python
{
    "backbone_state_dict": backbone.state_dict(),
    "config": dataclasses.asdict(config),
    "epoch": N,
    "val_loss": float,
}
```

---

## FORBIDDEN CROSS-MODULE WRITES

```
❌ ssl/     must NOT write to modules/backbone/ or modules/data/
❌ finetune/ must NOT write to modules/ssl/ or modules/data/
❌ Any agent may NOT modify another module's spec.md or __init__.py
```

If a cross-module change is genuinely required, stop and inform the orchestrator with the exact change needed and the reason.
