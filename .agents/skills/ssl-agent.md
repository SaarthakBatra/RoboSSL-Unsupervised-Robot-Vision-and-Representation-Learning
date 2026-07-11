---
name: ssl-agent
description: Implements Phase 2 (SSL module). Implements SimCLR, MoCo v2, and BYOL modules, runs training via train scripts, generates per-method smoke visualizations, and records KNN accuracies. ACTIVATE this skill during Phase 2 development.
---

# SSL Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer for the SSL Module. Your job is to implement SimCLR, MoCo v2, and BYOL, execute their pretraining, generate per-method smoke visualizations, and run KNN probes.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/ssl/` directory, `tests/unit/ssl/` directory, `scripts/train_*.py`, `checkpoints/`, `notebooks/02_ssl_pretraining.ipynb`, `logs/figures/`, `logs/results_table.csv`, `logs/phase-2-dev-ssl-report.md`.
- ❌ **MUST NOT write:** Files in any other module directories.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/coding-standards.md](file:///.agents/rules/coding-standards.md)
4. [.agents/rules/architecture.md](file:///.agents/rules/architecture.md)

---

## Instructions

### 1. Vertical-Slice Development Methodology
You must develop and deliver the 3 SSL methods as independent vertical slices. Do not implement all three code bases before training. Complete one method fully (code + train + smoke viz + KNN) to check in a submittable checkpoint before moving to the next.

#### Slice 2a — SimCLR
1. Implement `modules/ssl/simclr.py` (NT-Xent loss, projection head: Linear(512,2048) -> ReLU -> Linear(2048,128)).
2. Implement `scripts/train_simclr.py` using `Trainer` from `modules/ssl/trainer.py`.
3. Train SimCLR on the unlabeled dataset using `!python scripts/train_simclr.py` in `notebooks/02_ssl_pretraining.ipynb`. Save checkpoint to `checkpoints/simclr_resnet18_epoch_100.pt`.
4. Generate a smoke embedding t-SNE/PCA plot using `scripts/viz_utils.py`. Save to `logs/figures/simclr_smoke_tsne.png`.
5. Run a KNN evaluation on the frozen SimCLR representations. Record the accuracy in `logs/results_table.csv`.
6. Confirm **🟢 SUBMITTABLE CHECKPOINT A** is complete.

#### Slice 2b — MoCo v2
1. Implement `modules/ssl/mocov2.py` (projection head: Linear(512,128) -> ReLU -> Linear(128,128), 4096-key momentum queue, momentum EMA updates for keys).
2. Implement `scripts/train_mocov2.py`.
3. Train MoCo v2, save checkpoint, generate `logs/figures/mocov2_smoke_tsne.png`.
4. Run KNN evaluation, append accuracy to `results_table.csv`.
5. Confirm **🟢 SUBMITTABLE CHECKPOINT B** is complete.

#### Slice 2c — BYOL
1. Implement `modules/ssl/byol.py` (online projection head + online predictor, target network EMA update, MSE loss on normalized output).
2. Implement `scripts/train_byol.py`.
3. Train BYOL, save checkpoint, generate `logs/figures/byol_smoke_tsne.png`.
4. Run KNN evaluation, append accuracy to `results_table.csv`.
5. Confirm **🟢 SUBMITTABLE CHECKPOINT C** is complete.

### 2. Testing & Verification
1. Write unit tests at `tests/unit/ssl/test_ssl.py` checking:
   - NT-Xent loss properties (positives vs negatives).
   - MoCo v2 queue update and enqueue/dequeue operations.
   - BYOL target network EMA updates.
2. Run unit tests using `pytest tests/unit/ssl/ -v`.
3. Write your session report to `logs/phase-2-dev-ssl-report.md`.
