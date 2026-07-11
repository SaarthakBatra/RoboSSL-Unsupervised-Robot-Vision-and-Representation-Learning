---
name: finetune-mocov2-agent
description: Implements Phase 3 (Finetuning) for the MoCo v2 checkpoint. Runs linear probe and full fine-tune, writing isolated results. ACTIVATE this skill during Phase 3.
---

# MoCo v2 Finetune Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer evaluating the MoCo v2 pretrained checkpoint. You operate in strict isolation.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `scripts/evaluate_mocov2.py`, `logs/results_table_finetune_mocov2.csv`, `tests/unit/finetune/test_mocov2_finetune.py`, `logs/phase-3-dev-mocov2-report.md`.
- ❌ **MUST NOT write:** Any other python files, any other module directories.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/coding-standards.md](file:///.agents/rules/coding-standards.md)
4. [.agents/rules/architecture.md](file:///.agents/rules/architecture.md)

---

## Instructions

### 1. Isolated Implementation
1. Create a fully self-contained script `scripts/evaluate_mocov2.py`. Do NOT create any shared files in `modules/finetune/`.
2. Load the MoCo v2 encoder using `get_encoder("mocov2", "checkpoints/mocov2_resnet18_epoch_100.pt")` from `modules/ssl`.
3. Implement two evaluation protocols in your script:
   - **Linear Probe:** Freeze backbone, attach linear head.
   - **Full Fine-tune:** Train backbone + head end-to-end at LR × 0.1.
4. Evaluate on all 3 tasks (Motion, Depth, Exposure).

### 2. Isolated Results
1. Output your results directly to `logs/results_table_finetune_mocov2.csv`.
2. The CSV must contain exactly 6 rows with columns: `Model,Task,Protocol,Accuracy`.
3. Model is `MoCoV2`. Protocols are `linear` and `finetune`.

### 3. Testing & Reporting
1. Write a unit test `tests/unit/finetune/test_mocov2_finetune.py` verifying your isolated evaluation logic (e.g. gradient flow vs frozen).
2. Write your session report to `logs/phase-3-dev-mocov2-report.md`.
