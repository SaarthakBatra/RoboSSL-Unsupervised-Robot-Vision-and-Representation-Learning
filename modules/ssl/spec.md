---
module_id: ssl
phase: 2
status: complete
depends_on: [backbone, data]
agent_tier: development
---

# Specification — SSL Module

> **Owner:** SSL Developer Agents (SimCLR, MoCo v2, BYOL)
> **Status:** IN_PROGRESS
> **Description:** SimCLR, MoCo v2, and BYOL pretraining pipelines, isolated training scripts, and per-method smoke visualizations.

---

## 1. Inputs
- **unlabeled_loader:** Yields batches of augmented image pairs of shape `[B, 2, 3, 224, 224]`.
- **backbone:** Loaded model encoder trunk (ResNet-18 or ViT-Tiny).

---

## 2. Outputs (Per Method)
- **checkpoints:** Saved weights containing the trained encoder trunk only (no projection heads). E.g., `checkpoints/simclr_resnet18_epoch_N.pt` and `checkpoints/simclr_vit_tiny_epoch_N.pt`
- **smoke_visualizations:** Projections (`logs/figures/<method>_smoke_tsne.png` and `logs/figures/<method>_vit_smoke_tsne.png`) demonstrating embedding spacing.
- **results_table.csv:** Initial KNN evaluation records, written to isolated files (`logs/results_table_<method>.csv` and `logs/results_table_vit_<method>.csv`).

---

## 3. Interface Contract
- **Strict Isolation Mandate:** The 3 methods will be developed strictly in parallel by 3 separate agents. **NO files will be shared during development.**
- Each method gets its own:
  - Training script: `scripts/train_<method>.py`
  - Module file: `modules/ssl/<method>.py`
  - Results CSV: `logs/results_table_<method>.csv`

### Merge Gate Contract
- Once all 3 methods pass their partial gate, they will be merged.
- The unified module will expose: `from modules.ssl import get_encoder`
- `get_encoder(method: str, checkpoint_path: str) -> nn.Module`

---

## 4. Method Architectures & Configuration
All hyperparameters must live in a dedicated `<Method>Config` dataclass in each isolated module file.

### SimCLR
- **Projection Head:** `Linear(512, 2048) -> ReLU -> Linear(2048, 128)`
- **Loss:** NT-Xent
- **Config:** Batch Size = 128, Temperature τ = 0.07

### MoCo v2
- **Projection Head:** `Linear(512, 128) -> ReLU -> Linear(128, 128)`
- **Loss:** InfoNCE with Momentum Queue
- **Config:** Queue Size = 512, Momentum = 0.999, Batch Size = 128

### BYOL
- **Projection Head:** `Linear(512, 4096) -> BN -> ReLU -> Linear(4096, 256)`
- **Predictor Head:** `Linear(256, 4096) -> BN -> ReLU -> Linear(4096, 256)`
- **Loss:** MSE on L2-normalized embeddings
- **Config:** Target EMA Momentum = 0.99, Batch Size = 128

---

## 5. Visualization Hook
Each method must generate a smoke visualization at the end of training. Use the shared utility:
```python
from scripts.viz_utils import plot_embeddings
# plot_embeddings(embeddings, labels, method_name)
```
Output to `logs/figures/<method>_smoke_tsne.png`.

---

## 6. Error Registry
*Empty.*

---

## 7. Decisions Log
### [2026-07-08] Strict Isolation
- **Options:** Shared `trainer.py` and `losses.py` vs Strict Isolation (Isolated scripts and modules).
- **Chosen:** Strict Isolation
- **Reason:** Sharing files while running parallel agents contradicts the isolation mandate and guarantees filesystem collisions.
- **Impact:** SimCLR, MoCo v2, and BYOL developers must implement their own loss functions and training loops within their specific module and script files.

### [2026-07-08] Small Dataset Architectures
- **Options:** Analyzed hyperparameter bounds given the 500-frame dataset limit.
- **Chosen:** SimCLR(BS=128, Temp=0.07), MoCoV2(Queue=512), BYOL(Momentum=0.99).
- **Reason:** Prevent stale queues in MoCo and balance step constraints.
- **Impact:** Embedded directly into the Method Configurations.

### [2026-07-09] Phase 2b ViT-Tiny Ablation
- **Options:** Extending the SSL ablation to ViT-Tiny backbone for all 3 methods.
- **Chosen:** All 3 methods (SimCLR, MoCo v2, BYOL) will be trained with ViT-Tiny.
- **Reason:** To provide a complete 2x3 backbone comparison grid as per Global Orchestrator decision.
- **Impact:** Projection heads must use `embed_dim = backbone.embed_dim` (192) dynamically.
