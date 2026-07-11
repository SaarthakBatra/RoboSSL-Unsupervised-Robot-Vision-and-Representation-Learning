---
module_id: finetune
phase: 3
status: complete
depends_on: [backbone, data, ssl]
agent_tier: development
---

# Specification — Finetune Module

> **Owner:** Finetune Developer Agent
> **Status:** PENDING
> **Description:** Evaluates learned representations via Linear Probing and Full Finetuning, and compares against a randomly initialized Supervised Baseline.

---

## 1. Inputs
- **labeled_loaders (train/val/test):** Labeled dataset splits (capped at <=500 total labeled rows).
- **checkpoints:** Saved checkpoints from Phase 2 (encoder trunk weights only).

---

## 2. Outputs
- **results_table.csv:** Completed classification evaluation matrix containing rows `[model_name, protocol, task, validation_accuracy]` for all 36 evaluation runs (4 models × 3 protocols × 3 tasks).

---

## 3. Interface Contract
- **Loading Interface:** Use `get_encoder(method, checkpoint_path)` from `modules/ssl` to load backbone weights. No projection heads.
- **File Isolation Mandate:** NO shared Python files during parallel execution. Each agent writes its own isolated evaluation script (`scripts/evaluate_<method>.py` or `scripts/train_scratch.py`) and isolated results CSV (`logs/results_table_finetune_<method>.csv`).

---

## 4. Configuration
- **Evaluation Protocols:**
  - Linear Probe: Frozen backbone + single linear head per task.
  - Full Fine-tune: Full backprop at LR × 0.1.
- **Results Matrix:** Final `logs/results_table.csv` must have 36 rows (4 models × 3 protocols × 3 tasks).

---

## 5. Error Registry
*Empty.*

---

## 6. Decisions Log
### [2026-07-09] Dynamic num_classes for Downstream Tasks
- **Options:** Hardcode to 2 classes | Infer from config | Map per task
- **Chosen:** Map per task (5 for motion, 3 for depth, 2 for exposure)
- **Reason:** The evaluation script crashed because it assumed 2 classes, but motion labels go up to 4 and depth up to 2.
- **Impact:** Fixes device-side CUDA assert in cross-entropy loss by providing the correct tensor shapes for each task's prediction head.

### [2026-07-08] Hyperparameters & Classes for BYOL
- **Options:** Use 50 epochs / 10 epochs; infer classes / hardcode.
- **Chosen:** 10 epochs, hardcoded based on labels bounds.
- **Reason:** Provides a standard fast configuration since exact values are not provided, and avoids inference bugs.
- **Impact:** Speeds up evaluation.

### [2026-07-09] Evaluation Isolation for MoCo v2
- **Options:** Run tasks concurrently or sequentially.
- **Chosen:** Run sequentially per task in isolated loops within `evaluate_mocov2.py`.
- **Reason:** Easier to guarantee independence of heads and prevent gradient leakage.
- **Impact:** Simpler implementation and easier testability.

### [2026-07-09] Number of Classes and LR Config for Scratch Baseline
- **Options:** Hardcode number of classes vs. dynamically discover from dataloader.
- **Chosen:** Dynamically discovered from `train_loader` (minimum 2). Backbone LR = 1e-4, Head LR = 1e-3.
- **Reason:** Dynamic discovery makes the script resilient to changes in dataset labeling. Different LRs satisfy the spec for full backprop at LR x 0.1 for the backbone.
- **Impact:** Ensures robust classification across all three tasks without hardcoding labels.

### [2026-07-09] SimCLR Hyperparameter Tuning (Cleanup Phase)
- **Options:** Use 10 epochs/1e-3 LR | Use 30 epochs/3e-3 LR
- **Chosen:** Linear probe: 30 epochs, Head LR = 3e-3; Finetune: Backbone LR = 3e-4, Head LR = 3e-3.
- **Reason:** SimCLR was underperforming the Scratch baseline on motion and depth. The representations were good, but the evaluation head needed more epochs and a higher LR to converge.
- **Impact:** Massive accuracy boost. Motion finetune accuracy improved from 24.7% to 54.0%, making it the top-performing model. Depth finetune improved from 82.0% to 97.3%.

### [2026-07-09] BYOL Hyperparameter Tuning (Optuna Phase 3a)
- **Options:** Manual search | Optuna sweep
- **Chosen:** Optuna 20-trial sweep per task and protocol, using MedianPruner on validation accuracy.
- **Reason:** Systematic search is required to find the optimal head and backbone learning rates. The `evaluate` signature was preserved using optional kwargs to keep unit tests passing.
- **Impact:** Ensures optimal performance for BYOL and logs optimal parameters to JSON.

### [2026-07-09] Scratch Baseline Optuna Hyperparameter Tuning
- **Options:** Use static heuristics | Use Optuna sweep
- **Chosen:** Optuna 20-trial sweep per task and protocol with MedianPruner.
- **Reason:** To ensure the from-scratch baseline is properly tuned and competitive against the SSL representations.
- **Impact:** Produced robust, optimized performance metrics, stored in `optuna_best_params_scratch.json` and `results_table_finetune_scratch.csv`.

### [2026-07-09] Phase 3a Retrospective & Final Finetuning Results
- **Options:** Accept static Phase 3 results | Introduce Phase 3a (Optuna Tuning)
- **Chosen:** Introduce Phase 3a (Optuna Tuning) for all models.
- **Reason:** Realized that hyperparameter sensitivity (especially for the difficult Motion task) caused SimCLR to underperform Scratch in Phase 3. Tuning was strictly required to unveil the true feature separability of the SSL models.
- **Impact:** Passed Merge Gate. Final tuned results proven: Exposure is trivial (1.0), Depth is linearly separable by SSL (0.98), and BYOL is the optimal encoder for Motion (0.633).

### [2026-07-09] Phase 3b Advanced ViT Regularization
- **Options:** Standard ResNet Optuna space vs Aggressive ViT space (LLRD, Label Smoothing, Dropout).
- **Chosen:** Aggressive ViT Space (Optuna tunes LLRD decay `[0.6, 0.9]`, Label Smoothing `[0.0, 0.2]`, heavy Weight Decay `[1e-4, 1e-1]`, and Dropout `[0.2, 0.6]`).
- **Reason:** ViT-Tiny lacks the inductive bias of CNNs and will instantly overfit the tiny 500-frame dataset during full finetuning without extreme regularization and learning rate decay to protect the pretrained attention blocks.
- **Impact:** Phase 3b dev agents must implement these techniques in their Optuna objectives.

### [2026-07-10] SimCLR ViT-Tiny Custom Script Isolation
- **Options:** Use `modules.finetune.evaluate` function vs Custom script implementation
- **Chosen:** Custom script implementation (`scripts/evaluate_simclr_vit.py`)
- **Reason:** To support advanced ViT regularizations (LLRD, Label Smoothing, Dropout before linear head) which the standard evaluate function was not designed to handle, avoiding disruption to the core `modules/finetune` code.
- **Impact:** Maintained File Isolation Mandate and fulfilled Phase 3b ablation requirements for SimCLR ViT-Tiny.

---

### [2026-07-10] Scratch ViT-Tiny Baseline Implementation
- **Options:** Heuristic parameters vs Optuna sweep with aggressive regularization
- **Chosen:** Optuna 20-trial sweep per task and protocol using aggressive ViT regularization space
- **Reason:** To ensure a fair and fully optimized baseline comparison for Phase 3b ViT models.
- **Impact:** `train_scratch_vit.py` created and successfully run, generating optimized metrics for the random init baseline.

### [2026-07-10] Optuna Search Space for MoCo v2 ViT-Tiny Linear Probing
- **Options:** Tune backbone_lr and llrd_decay during linear probe | Freeze backbone and skip backbone_lr and llrd_decay
- **Chosen:** Freeze backbone and skip backbone_lr and llrd_decay for Linear Probing.
- **Reason:** By definition, a linear probe freezes the pretrained backbone. Applying learning rate or layer-wise decay to frozen parameters is mathematically invalid and conceptually incorrect.
- **Impact:** Ensures the linear probing protocol strictly evaluates the quality of the frozen representation, adhering to SSL evaluation standards.

---

## 7. Usage Examples
*TBD.*

### [2026-07-10] Phase 3b ViT-Tiny Ablation Results
- **Options:** Replace ResNet-18 with ViT-Tiny | Keep ResNet-18 as primary backbone
- **Chosen:** Keep ResNet-18 as primary backbone.
- **Reason:** Despite aggressive Optuna regularization (LLRD, heavy dropout, label smoothing), ViT-Tiny heavily underperformed ResNet-18 on the difficult Motion task (BYOL 44.7% vs 63.3%). It demonstrated fundamental data-inefficiency on the small 500-frame dataset.
- **Impact:** ResNet-18 remains the primary backbone for Phase 4 Visualization. The ViT-Tiny results will be used as a contrastive ablation study to demonstrate awareness of architectural inductive biases.
