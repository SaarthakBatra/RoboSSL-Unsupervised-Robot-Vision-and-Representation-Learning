# SSL Module

> Performs self-supervised pretraining.

---

## 1. What This Module Does
This module contains three isolated Self-Supervised Learning (SSL) implementations:
- **SimCLR** (Contrastive learning with NT-Xent)
- **MoCo v2** (Contrastive learning with Momentum Queue)
- **BYOL** (Predictive learning with Exponential Moving Average target)

Each method is trained independently on the unlabeled dataset and produces an isolated checkpoint containing the trained backbone embeddings.
In Phase 2, these were trained on the ResNet-18 backbone.
In Phase 2b, they were also trained on the ViT-Tiny backbone as an ablation study.

---

## 2. Setup & Execution
The three methods have distinct training scripts for ResNet-18 and ViT-Tiny:
- `python scripts/train_simclr.py` / `train_simclr_vit.py`
- `python scripts/train_mocov2.py` / `train_mocov2_vit.py`
- `python scripts/train_byol.py` / `train_byol_vit.py`

Once all methods are trained, they can be imported via the unified interface:
```python
from modules.ssl import get_encoder
encoder_rn18 = get_encoder("simclr", "checkpoints/simclr_resnet18_epoch_100.pt")
encoder_vit = get_encoder("simclr", "checkpoints/simclr_vit_tiny_epoch_100.pt")
```

---

## 3. Configuration Parameters
- All hyperparameter configurations (e.g., `SimCLRConfig`, `MoCoV2Config`, `BYOLConfig`) are contained directly within their respective isolated module files (e.g., `simclr.py` and `simclr_vit.py`).

---

## 4. Example Outputs
- **Checkpoints:** `checkpoints/<method>_resnet18_epoch_100.pt` and `checkpoints/<method>_vit_tiny_epoch_100.pt` (saving the backbone weights ONLY, projecting heads discarded).
- **Smoke Visualizations:** `logs/figures/<method>_smoke_tsne.png` and `logs/figures/<method>_vit_smoke_tsne.png`
- **Initial Metrics:** `logs/results_table_<method>.csv` and `logs/results_table_vit_<method>.csv` containing the KNN probe accuracy.

---

## 5. Developer Retrospective
- **Successes:** Successfully implemented SimCLR, MoCo v2, and BYOL with isolated projection heads.
- **Challenges:** Tuning the BYOL exponential moving average (EMA) momentum was critical; early runs suffered from representation collapse before adopting the standard 0.99 coefficient.
- **Lessons:** Contrastive methods are highly sensitive to batch size constraints; MoCo v2's memory queue effectively mitigated hardware batch size limits.
