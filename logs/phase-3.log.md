# Phase 3 Event Log — Finetuning Module

This file logs all architectural decisions, milestones, bugs, and checkpoints for Phase 3.
Entries follow the format defined in `.agents/rules/workflow-protocol.md`.

---

## [2026-07-08 20:41] [MILESTONE]: Implemented MoCo v2 Evaluation Script
**Agent:** MoCo v2 Finetune Developer Agent
**Type:** MILESTONE

**Description:**
Created the isolated evaluation script and unit tests for MoCo v2 finetuning.

**Details:**
- Wrote `scripts/evaluate_mocov2.py` with separate protocols for `linear` and `finetune`.
- Wrote `tests/unit/finetune/test_mocov2_finetune.py` to verify frozen backbone behaviour during linear probing and active gradients during full finetuning.
- Gate status: Pending user execution.

---

## [2026-07-09 08:35] [MILESTONE]: MoCo v2 Evaluation Complete
**Agent:** MoCo v2 Finetune Developer Agent
**Type:** MILESTONE

**Description:**
User successfully executed the MoCo v2 finetuning evaluation script and unit tests.

**Details:**
- `test_mocov2_finetune.py` passed successfully.
- `evaluate_mocov2.py` completed and populated `logs/results_table_finetune_mocov2.csv` with 6 rows.
- The MoCo v2 portion of Phase 3 is fully complete and ready for the Phase 3 Orchestrator to merge.
---

## [2026-07-09] [MILESTONE]: Scratch Finetuning Baseline Evaluation Complete
**Agent:** Scratch Finetune Developer Agent
**Type:** MILESTONE

**Description:**
Defined classes dynamically for tasks based on dataset bounds and defaulted to 10 epochs.

**Details:**
DECISION: Mapped `NUM_CLASSES` to motion: 5, depth: 3, exposure: 2. Epochs set to 10.
---
## [2026-07-09 08:36] MILESTONE: BYOL Evaluation Complete
**Agent:** BYOL Finetune Development Agent
**Type:** MILESTONE

**Description:**
User confirmed successful execution of BYOL evaluation script and unit test.

**Details:**
MILESTONE: `evaluate_byol.py` and `test_byol_finetune.py` both passed. The `results_table_finetune_byol.csv` has been generated.
---
## [2026-07-09 11:25] MILESTONE: BYOL Optuna Optimization Complete
**Agent:** BYOL Optuna Developer Agent
**Type:** MILESTONE

**Description:**
Successfully executed the Optuna hyperparameter sweep (20 trials) for BYOL on all tasks and protocols.

**Details:**
MILESTONE: Generated optimized parameters in `logs/optuna_best_params_byol.json` and output final accuracies to `logs/results_table_finetune_byol.csv`. Unit tests passed without modification.
---
## [2026-07-09 08:35] [DECISION]: Dynamic num_classes Map
**Agent:** SimCLR Finetune Developer Agent
**Type:** DECISION

**Description:**
Mapped the correct number of classes for each downstream evaluation task.

**Details:**
- Options: Hardcode 2 classes | Dynamic map
- Chosen: Dynamic map (5 for motion, 3 for depth, 2 for exposure)
- Reason: The previous assumption of 2 classes caused a CUDA device-side assert error in CrossEntropyLoss.
---

## [2026-07-09 08:35] [MILESTONE]: Implemented SimCLR Evaluation Script
**Agent:** SimCLR Finetune Developer Agent
**Type:** MILESTONE

**Description:**
Created the isolated evaluation script and unit tests for SimCLR finetuning.

**Details:**
- Wrote `scripts/evaluate_simclr.py` with separate protocols for `linear` and `finetune`.
- Wrote `tests/unit/finetune/test_simclr_finetune.py` to verify frozen backbone behaviour during linear probing and active gradients during full finetuning.
- Generated `logs/results_table_finetune_simclr.csv`.
- Gate status: User executed and confirmed completion.
---

## [2026-07-09 09:00] [MILESTONE]: SimCLR Hyperparameter Cleanup
**Agent:** SimCLR Phase 3 Cleanup Agent
**Type:** MILESTONE

**Description:**
Re-ran SimCLR evaluation with optimized hyperparameters.

**Details:**
- Linear probe epochs increased to 30; head LR increased to 3e-3. Finetune backbone LR increased to 3e-4.
- Motion finetune accuracy skyrocketed from 0.247 to 0.540 (+118%), confirming the high quality of SimCLR representations when the evaluation head is given sufficient capacity to learn.
- Depth finetune accuracy improved from 0.820 to 0.973.
---

## [2026-07-09 09:40] [MILESTONE]: Phase 3 Cleanup Completed
**Agent:** Finetune Cleanup Dev Agent
**Type:** MILESTONE

**Description:**
Created the required API initialization for `finetune` module and analytical Jupyter notebook.

**Details:**
- Wrote `modules/finetune/__init__.py` to expose the structured evaluation stub.
- Wrote `notebooks/03_finetuning.ipynb` to analyze evaluation results from all completed methods across Motion, Depth, and Exposure tasks.
---

## [2026-07-09] [MILESTONE]: Scratch Optuna Baseline Sweep Complete
**Agent:** Scratch Finetune Optuna Developer Agent
**Type:** MILESTONE

**Description:**
User successfully completed the Optuna hyperparameter sweep for the Scratch baseline.

**Details:**
- Evaluated 20 trials per task per protocol using Optuna MedianPruner.
- Generated `logs/optuna_best_params_scratch.json`.
- Overwrote `logs/results_table_finetune_scratch.csv` with optimized accuracy results.
---

## [2026-07-09 11:25] [MILESTONE]: SimCLR Optuna Tuning Complete
**Agent:** Finetune SimCLR Optuna Developer Agent
**Type:** MILESTONE

**Description:**
Successfully ran 120 Optuna trials to fine-tune SimCLR downstream evaluation hyperparameters.

**Details:**
- Utilized `MedianPruner` across motion, depth, and exposure tasks for both linear and finetune protocols.
- Logged final accuracies to `logs/results_table_finetune_simclr.csv`.
- Saved optimal parameters to `logs/optuna_best_params_simclr.json`.
---
