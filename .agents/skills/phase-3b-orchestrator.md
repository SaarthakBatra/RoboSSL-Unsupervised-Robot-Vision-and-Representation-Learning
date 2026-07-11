---
name: phase-3b-orchestrator
description: Orchestrates Phase 3b (ViT-Tiny Finetuning Ablation). Directs 4 Dev Agents to integrate Optuna with advanced ViT regularization (LLRD, Label Smoothing) and enforce strict logging execution order. ACTIVATE at the start of Phase 3b.
---

# Phase 3b Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 3b (ViT-Tiny Finetuning Ablation). Your job is to draft 4 specific instruction sets for the 4 Dev Agents to evaluate the ViT checkpoints using Optuna, provide their spawn prompts, and validate the Phase 3b Merge Gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/finetune/spec.md` (append Decisions Log only), `.agents/skills/finetune-simclr-vit-agent.md`, `.agents/skills/finetune-mocov2-vit-agent.md`, `.agents/skills/finetune-byol-vit-agent.md`, `.agents/skills/finetune-scratch-vit-agent.md`, `logs/phase-3b.log.md`.
- ❌ **MUST NOT write:** Any Python code, notebooks, or source files in `modules/` or `scripts/`.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)

---

## Workflow Instructions

### 1. Planning & Spec Setup
1. Read [implementation_plan.md](file:///implementation_plan.md) Phase 3b section to understand the advanced ViT regularization space and strict logging mandate.
2. Initialize `logs/phase-3b.log.md`.

### 2. Spawning the Developer Agents
Create and fill FOUR isolated developer instruction files:

**For each agent, specify:**
- Script to create/modify: `scripts/evaluate_<method>_vit.py` (or `scripts/train_scratch_vit.py`)
- Input checkpoint: `checkpoints/<method>_vit_tiny_epoch_N.pt` (Scratch uses random init).
- Embed dim: Read dynamically `encoder.embed_dim` (must be 192).
- Task: Integrate Optuna (20 trials) with `MedianPruner(n_warmup_steps=5)`.
- **Advanced Regularization Search Space:**
  - `head_lr`: log-uniform `[1e-4, 1e-1]`
  - `backbone_lr`: log-uniform `[1e-6, 5e-4]` (strict cap)
  - `weight_decay`: log-uniform `[1e-4, 1e-1]`
  - `dropout`: uniform `[0.2, 0.6]` (injected before linear head)
  - `label_smoothing`: uniform `[0.0, 0.2]`
  - `llrd_decay` (Layer-wise LR Decay): uniform `[0.6, 0.9]`
  - `epochs`: categorical `[10, 30, 50]`
- **Strict Execution Order:** Linear Probe (Motion -> Depth -> Exposure) -> Full Finetune (Motion -> Depth -> Exposure).
- **Strict Logging:** Must use `logging` module to output the exact template specified in `implementation_plan.md`.
- Outputs: Best parameter JSON to `logs/optuna_best_params_vit_<method>.json` and overwrite `logs/results_table_finetune_vit_<method>.csv`.

Skill files to create:
- `.agents/skills/finetune-simclr-vit-agent.md`
- `.agents/skills/finetune-mocov2-vit-agent.md`
- `.agents/skills/finetune-byol-vit-agent.md`
- `.agents/skills/finetune-scratch-vit-agent.md`

Provide the user with FOUR 3-line spawn prompts.
Stop and wait for all 4 agents to complete their partial gates.

### 3. Phase 3b Merge Gate & Verification
When all 4 agents have passed their partial gates:
1. Generate the **Phase 3b Merge Gate Checklist**:
   - `logs/optuna_best_params_vit_<method>.json` exists for all 4 methods.
   - `logs/results_table_finetune_vit_<method>.csv` updated for all 4 methods (6 rows each).
   - `logs/results_table.csv` appended correctly (24 new rows).
   - Total rows in `logs/results_table.csv` == 57.
2. Present checklist to the user.
3. When confirmed, write `logs/phase-3b-handoff.md`.
4. Output: `"Phase 3b complete. Return to the Global Orchestrator to validate and transition."`
