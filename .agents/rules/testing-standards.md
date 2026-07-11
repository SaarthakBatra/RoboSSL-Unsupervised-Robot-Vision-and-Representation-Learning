---
trigger: model_decision
description: Testing standards, pytest structure, test naming conventions, phase gate validations, and smoke test specifications.
---

# Testing Standards — ERIC Robotics

> This file defines testing requirements for all modules.
> Dev agents must write and execute tests according to these specifications.

---

## TEST SUITE STRUCTURE

All tests must reside in the `tests/` directory at the repository root:

```
tests/
├── unit/
│   ├── backbone/
│   │   └── test_backbone.py
│   ├── data/
│   │   └── test_data.py
│   ├── ssl/
│   │   └── test_ssl.py
│   └── finetune/
│       └── test_finetune.py
├── integration/
│   └── test_integration.py     # Check interactions between data loader and encoders
└── e2e/
    └── smoke_test.py          # 50-frame pipeline verification script
```

---

## TEST NAMING CONVENTIONS

- **Test Files:** Must be prefixed with `test_` and match the module/component name (e.g., `test_dataset.py`).
- **Test Classes (Optional):** Must use `PascalCase` and start with `Test` (e.g., `class TestTUMDataset:`).
- **Test Functions:** Must use `snake_case` and start with `test_` (e.g., `def test_dataloader_batch_shape():`).

---

## UNIT TESTING WITH PYTEST

- Run unit tests using the command: `pytest tests/unit/<module>/ -v`
- Avoid downloading external datasets during unit testing. Use mock data or tiny synthetic tensors.
- **Example unit test pattern:**

```python
import pytest
import torch
from modules.backbone.resnet import get_backbone

def test_resnet18_output_shape():
    """Verify ResNet-18 returns correct feature dimensions."""
    model = get_backbone("resnet18")
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 512), f"Expected shape (2, 512), got {out.shape}"
```

---

## E2E SMOKE TEST SPECIFICATION (`tests/e2e/smoke_test.py`)

Every phase must ensure the project remains E2E runnable. The `smoke_test.py` validates the entire flow using a subset of the dataset:

1. **Dataset Size:** Run on exactly 50 raw frames (temporal stride 10).
2. **Backbone:** ResNet-18.
3. **Pretraining (SSL):** SimCLRNTXent loss for exactly 3 epochs.
4. **Finetuning:** Linear probe on frozen embeddings for exactly 2 epochs.
5. **Assertion:** The test succeeds if it runs from start to finish without generating `NaN` loss or throwing an exception.
6. **Execution Command:** `python tests/e2e/smoke_test.py`

---

## PHASE GATE VALIDATIONS

Before a Phase Orchestrator can declare a phase complete, the developer must prove passage of the gate checks.

### Phase 0 (Backbone) Gate
- `pytest tests/unit/backbone/ -v` passes.
- Output dimensions match (ResNet-18 -> 512, ViT-Tiny -> 192).

### Phase 1 (Data) Gate
- `pytest tests/unit/data/ -v` passes.
- `reviewed_labels.csv` contains `<= 500` total rows (ceiling) and `>= 400` reviewed rows (floor).
- Untrained backbone embedding plots (`logs/figures/embedding_sanity_motion.png`, `embedding_sanity_depth.png`, and `embedding_sanity_exposure.png`) exist and are non-empty.

### Phase 2 Partial Gates (2a SimCLR, 2b MoCo, 2c BYOL)
- Method-specific tests (`pytest tests/unit/ssl/test_<method>.py -v`) pass.
- Checkpoint exists at `checkpoints/<method>_resnet18_epoch_N.pt`.
- Embeddings are validated as finite (no `NaN` or `inf`) and L2-normalized.
- Smoke visualization plot (`logs/figures/<method>_smoke_tsne.png`) exists.
- KNN accuracy for all three tasks (Motion, Depth, Exposure) is entered into `logs/results_table_<method>.csv` and exceeds random chance thresholds (Motion: >0.20, Depth: >0.33, Exposure: >0.33).

### Phase 2 Merge Gate
- `logs/results_table.csv` contains all three methods successfully concatenated.
- All three checkpoints can be loaded via `get_encoder()` in the unified `modules/ssl/__init__.py`.

### Phase 3 Partial Gates (3a SimCLR, 3b MoCo, 3c BYOL, 3d Scratch)
- Isolated evaluation script runs without error for both protocols.
- Method-specific results CSV (`logs/results_table_finetune_<method>.csv`) exists with 6 rows (2 protocols × 3 tasks).
- All accuracy values are non-zero and finite.

### Phase 3 Merge Gate
- `logs/results_table.csv` contains all 33 rows fully populated (KNN from Phase 2 + linear + finetune from Phase 3; Scratch has no KNN row by design).
- All SSL linear and fine-tune accuracies > scratch equivalents (SSL must beat random init).
- Full fine-tune accuracy > linear probe accuracy for all SSL methods (general trend).
- `pytest tests/unit/finetune/ -v` → all green.

### Phase 3a Partial Gates (3a-i SimCLR, 3a-ii MoCo, 3a-iii BYOL, 3a-iv Scratch)
- Optuna study completes all 20 trials per task/protocol.
- `logs/results_table_finetune_<method>.csv` is updated with optimized accuracies.
- Best parameters are dumped to a JSON file in `logs/`.

### Phase 3a Merge Gate
- `logs/results_table.csv` is updated with the new tuned accuracies.
- Tuned accuracies are ≥ the original Phase 3 accuracies.

### Phase 2b Partial Gates (2b-i SimCLR-ViT, 2b-ii MoCo-ViT, 2b-iii BYOL-ViT)
- Method trains without NaN loss using ViT-Tiny backbone.
- Checkpoint exists at `checkpoints/<method>_vit_tiny_epoch_N.pt` and loads via `get_encoder()`.
- Embeddings are finite and L2-normalized (output dim must be 192).
- Smoke viz PNG exists at `logs/figures/<method>_vit_smoke_tsne.png`.
- KNN accuracy is non-zero and finite (below ResNet-18 baseline is acceptable — this is a valid finding).

### Phase 2b Merge Gate
- All 3 ViT-Tiny KNN CSVs exist (`logs/results_table_vit_<method>.csv`).
- `modules/ssl/__init__.py` correctly loads ViT-Tiny checkpoints via `get_encoder()`.

### Phase 3b Partial Gates (per method)
- Optuna study completes all 20 trials per task/protocol.
- Isolated evaluation script outputs logs matching the required execution order (linear then finetune).
- Method-specific results CSV (`logs/results_table_finetune_vit_<method>.csv`) populated with 6 rows.
- Best parameters dumped to a JSON file in `logs/optuna_best_params_vit_<method>.json`.

### Phase 3b Merge Gate
- All 4 ViT-Tiny finetune CSVs exist (SimCLR, MoCo, BYOL, Scratch).
- Results appended to `logs/results_table.csv` (24 new rows added: 4 methods × 2 protocols × 3 tasks).
- Total rows in `logs/results_table.csv` equal 57.

### Phase 4 (Polish & Metrics) Gate
- Final 4x2 PCA vs t-SNE grid image (`logs/figures/final_comparison_grid.png`) exists and is populated.
- Clustering metrics CSV (`logs/clustering_metrics.csv`) exists and values are mathematically valid (e.g. Silhouette score in `[-1, 1]`).
- SIFT/ORB classical baselines comparison is generated.
- Augmentation study plot has at least 4 data points.
