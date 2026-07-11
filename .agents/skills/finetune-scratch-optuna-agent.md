---
name: finetune-scratch-optuna-agent
description: Modifies scripts/train_scratch.py to perform Optuna hyperparameter optimization. Runs 20 trials per task/protocol.
---

# Scratch Baseline Optuna Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer responsible for running Optuna hyperparameter sweeps on the from-scratch baseline evaluation.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `scripts/train_scratch.py`, `logs/optuna_best_params_scratch.json`, `logs/results_table_finetune_scratch.csv`, `logs/phase-3a-dev-scratch-optuna-report.md`.
- ❌ **MUST NOT write:** Any other python files or module directories.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/coding-standards.md](file:///.agents/rules/coding-standards.md)

---

## Instructions

### 1. Integrate Optuna
1. Modify `scripts/train_scratch.py` to use Optuna for hyperparameter optimization.
2. Conduct independent studies per task (motion, depth, exposure) and protocol (linear, finetune).
3. Set `n_trials=20` for each study.
4. Enable `optuna.pruners.MedianPruner()` to stop unpromising trials early.

### 2. Search Space
Use exactly this search space:
- `head_lr`: log-uniform `[1e-4, 1e-1]`
- `backbone_lr` (finetune only): log-uniform `[1e-5, 1e-3]`
- `weight_decay`: log-uniform `[1e-6, 1e-2]`
- `epochs`: categorical `[10, 30, 50]`

### 3. Outputs
1. The script must output the best parameters as JSON to `logs/optuna_best_params_scratch.json`.
2. The script must overwrite `logs/results_table_finetune_scratch.csv` with the final optimized accuracies.
3. Upon completion, write your session report to `logs/phase-3a-dev-scratch-optuna-report.md`.
