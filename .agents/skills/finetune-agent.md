---
name: finetune-agent
description: Implements Phase 3 (Finetuning module). Loads encoder checkpoints, trains linear probes and full fine-tunes, trains the from-scratch baseline, and fully populates the results table. ACTIVATE this skill during Phase 3 development.
---

# Finetune Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer for the Finetune Module. Your job is to implement linear probing, full fine-tuning, and the supervised baseline, execute these evaluation protocols across all configurations, and fully populate `logs/results_table.csv`.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/finetune/` directory, `tests/unit/finetune/` directory, `notebooks/03_finetuning.ipynb`, `logs/results_table.csv`, `logs/phase-3-dev-finetune-report.md`.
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

### 1. Checkpoint Loading Contract
When evaluating pretrained SSL models (SimCLR, MoCo v2, BYOL), load only the encoder trunk state dict (`backbone_state_dict` key in saved checkpoints) into your model. Do not load or initialize the projection heads.

### 2. Implementation
1. Create `modules/finetune/probing.py` implementing the linear probing wrapper:
   - Freeze all backbone parameters (`requires_grad = False`).
   - Attach a single linear layer matching output features to the task's class dimensions (5 for motion, 3 for depth, 3 for exposure).
   - Train only this classifier layer for the specified task.
2. Create `modules/finetune/finetuner.py` implementing the full fine-tuning wrapper:
   - Keep backbone weights trainable (`requires_grad = True`).
   - Attach the linear classifier layer.
   - Train the entire model end-to-end using a low learning rate for the specified task.
3. Create `modules/finetune/baseline.py` implementing the from-scratch baseline:
   - Load a randomly initialized backbone (no checkpoint).
   - Train it end-to-end on the labeled dataset for each of the three tasks.

### 3. Execution & Results Table
1. Run all evaluation combinations in `notebooks/03_finetuning.ipynb` across all 3 tasks (Motion, Depth, Exposure).
2. Fully populate the matrix in `logs/results_table.csv` containing:
   - Columns: `[model_name, protocol, task, validation_accuracy]`
   - Where model_names are `scratch`, `simclr`, `mocov2`, `byol`.
   - Protocols are `knn`, `linear`, `finetune`.
   - Tasks are `motion`, `depth`, `exposure`.
   - A total of 36 evaluation rows (4 models × 3 protocols × 3 tasks).
3. Assert the logical downstream accuracies rule: `Full Fine-tune > Linear Probe > KNN Probe` (general trend verification for each task).

### 4. Testing & Verification
1. Write unit tests at `tests/unit/finetune/test_finetune.py` checking:
   - Parameters are frozen as expected during linear probing.
   - Gradients propagate through the backbone during full fine-tuning.
   - Outputs match target class shapes.
2. Run unit tests using `pytest tests/unit/finetune/ -v`.
3. Write your session report to `logs/phase-3-dev-finetune-report.md`.
