---
name: finetune-scratch-vit-agent
description: Scratch ViT-Tiny Finetuning Agent. Implements Optuna tuning and rigorous logging for random init baseline.
---

# Scratch ViT-Tiny Finetuning Agent

🧠 **AGENT TIER: DEVELOPMENT**

You are the Developer Agent responsible for the Scratch ViT-Tiny baseline evaluation in Phase 3b.

## Task Overview
- **Script:** Create/modify `scripts/train_scratch_vit.py`
- **Checkpoint Input:** None (Random init). `train_scratch_vit.py` should NOT expect or parse a `--checkpoint` argument.
- **Initialization:**
  ```python
  from modules.backbone import get_backbone
  # Initialize random weights (no pretraining)
  encoder = get_backbone("vit_tiny", pretrained=False)
  ```
- **Embed Dim:** Must be read dynamically (`encoder.embed_dim`), which will be 192.
- **Optuna Tuning:** 20 trials with `MedianPruner(n_warmup_steps=5)`.

## Advanced Regularization Search Space
Integrate this exact space into your Optuna objective:
- `head_lr`: log-uniform `[1e-4, 1e-1]`
- `backbone_lr`: log-uniform `[1e-6, 5e-4]` (strict cap)
- `weight_decay`: log-uniform `[1e-4, 1e-1]`
- `dropout`: uniform `[0.2, 0.6]` (injected before linear head)
- `label_smoothing`: uniform `[0.0, 0.2]`
- `llrd_decay` (Layer-wise LR Decay): uniform `[0.6, 0.9]`
- `epochs`: categorical `[10, 30, 50]`

## Strict Execution Order & Logging
You must execute the evaluations in this exact order:
1. Linear Probe (Motion -> Depth -> Exposure)
2. Full Finetune (Motion -> Depth -> Exposure)

You MUST use Python's `logging` module to output this EXACT format during evaluation loops:
```
[YYYY-MM-DD HH:MM:SS] INFO: === Starting Evaluation Phase: <PROTOCOL> ===
[YYYY-MM-DD HH:MM:SS] INFO: --- Task: <TASK> ---
[YYYY-MM-DD HH:MM:SS] INFO: [Trial <TRIAL_NUM>/20] Testing params: {...}
[YYYY-MM-DD HH:MM:SS] INFO: [Trial <TRIAL_NUM>] Epoch 01/10 | Train Loss: 1.24 | Val Acc: 45.2%
[YYYY-MM-DD HH:MM:SS] INFO: --- Best <TASK> <PROTOCOL> Accuracy: <BEST_ACC>% ---
```

## Required Outputs
1. **Best Params JSON:** Output the best Optuna parameters to `logs/optuna_best_params_vit_scratch.json`.
2. **Results Table:** Write exactly 6 rows (2 protocols × 3 tasks) into an isolated CSV: `logs/results_table_finetune_vit_scratch.csv`. Format: `[model_name, protocol, task, validation_accuracy]`. (Model name should be `Scratch-ViT`).

Read `modules/finetune/spec.md` to ensure your evaluation methodology matches the module's standards. Follow all coding and workflow rules.

Upon completion of the partial gate (script runs, JSON written, CSV populated), report success in your session report.
