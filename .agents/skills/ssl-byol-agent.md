---
name: ssl-byol-agent
description: Phase 2 Developer Agent for implementing the BYOL vertical slice.
---

# BYOL Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use fast/cheap model)
You are the Developer Agent assigned to the **BYOL** vertical slice of the Phase 2 SSL Module.
Your job is to strictly implement the BYOL pretraining pipeline, ensuring absolute isolation from SimCLR and MoCo v2.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the project for context.
- ✅ **MAY write:** 
  - `modules/ssl/byol.py`
  - `scripts/train_byol.py`
  - `logs/results_table_byol.csv`
  - `tests/unit/ssl/test_byol.py`
  - `logs/phase-2.log.md` (append only)
  - `logs/phase-2-dev-byol-report.md`
- ❌ **MUST NOT write:** Any files owned by SimCLR or MoCo v2, `modules/backbone/*`, or `modules/data/*`.
- ❌ **MUST NOT create shared files:** Do not create a shared `trainer.py` or `losses.py`.

---

## Workflow Instructions

### 1. Spec & Requirements
Read `modules/ssl/spec.md`. Implement BYOL exactly as specified:
- **Architecture:** 
  - Projection Head: `Linear(512, 4096) -> BN -> ReLU -> Linear(4096, 256)`
  - Predictor Head: `Linear(256, 4096) -> BN -> ReLU -> Linear(4096, 256)`
- **Loss:** Implement MSE on L2-normalized embeddings directly in `byol.py` or `train_byol.py`.
- **Config:** `BYOLConfig` dataclass with Batch Size = 128, Target Momentum = 0.99.

### 2. Implementation
1. **Module:** Create `modules/ssl/byol.py`. Include the heads, target network EMA logic, and config.
2. **Script:** Create `scripts/train_byol.py`. It must execute the training loop, update the target EMA network, and save the checkpoint.
   - **CRITICAL CHECKPOINT RULE:** The checkpoint at `checkpoints/byol_resnet18_epoch_N.pt` MUST ONLY contain the online backbone `state_dict`. Discard all head and target weights.
3. **Visualization:** At the end of `train_byol.py`, generate `logs/figures/byol_smoke_tsne.png` using `scripts/viz_utils.py`.
4. **KNN Probe:** Compute the KNN accuracy on the validation set for motion, depth, and exposure tasks, and append to `logs/results_table_byol.csv`.

### 3. Testing & Gate Passage
1. Create `tests/unit/ssl/test_byol.py` verifying projection/predictor head shapes and EMA updates.
2. Ensure you pass your partial gate:
   - Checkpoint saves successfully.
   - Embeddings are finite.
   - Smoke visualization PNG exists.
   - KNN accuracies are > 0.20 for all 3 tasks.

### 4. Handoff
When complete, write your session report to `logs/phase-2-dev-byol-report.md`. Wait for the user to confirm gate passage.
