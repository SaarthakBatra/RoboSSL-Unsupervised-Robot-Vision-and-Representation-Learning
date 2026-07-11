---
name: phase-2b-orchestrator
description: Orchestrates Phase 2b (ViT-Tiny SSL ablation). Trains SimCLR, MoCo v2, and BYOL with the ViT-Tiny backbone in parallel. Produces backbone comparison checkpoints and KNN results for Phase 4. ACTIVATE this skill at the start of Phase 2b.
---

# Phase 2b Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 2b (ViT-Tiny SSL Ablation). Your job is to write 3 isolated dev agent skill files, provide 3 spawn prompts, and validate the Phase 2b Merge Gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/ssl/spec.md` (append Decisions Log only), `.agents/skills/ssl-simclr-vit-agent.md`, `.agents/skills/ssl-mocov2-vit-agent.md`, `.agents/skills/ssl-byol-vit-agent.md`, `logs/phase-2b.log.md`.
- ❌ **MUST NOT write:** Any Python code, notebooks, or source files in `modules/` or `scripts/`.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/architecture.md](file:///.agents/rules/architecture.md)

---

## Critical Architecture Rule — Read This First

From `.agents/rules/architecture.md`:
> **ViT-Tiny | 192d | Best SSL method only (ablation)**

This rule has been **superseded** by the Global Orchestrator decision recorded in `implementation_plan.md` Phase 2b:
> All 3 SSL methods (SimCLR, MoCo v2, BYOL) are trained with ViT-Tiny for a complete 2×3 backbone comparison grid.

Projection heads must use `embed_dim = backbone.embed_dim` (192) — **never hardcode 512**.

---

## Workflow Instructions

### 1. Planning & Spec Setup
1. Read [implementation_plan.md](file:///implementation_plan.md) Phase 2b section.
2. Read [modules/ssl/spec.md](file:///modules/ssl/spec.md) for the existing ResNet-18 config (Phase 2b uses identical hyperparameters — only the backbone changes).
3. Append to `modules/ssl/spec.md` Decisions Log:
   - Record that Phase 2b extends the SSL ablation to ViT-Tiny backbone for all 3 methods.
4. Initialize `logs/phase-2b.log.md`.

### 2. Spawning the Developer Agents
Create and fill THREE isolated developer instruction files:

**For each agent, specify:**
- Backbone: `vit_tiny` (never `resnet18`)
- All hyperparameters: identical to Phase 2 ResNet decisions
- Isolated script: `scripts/train_<method>_vit.py`
- Isolated checkpoint: `checkpoints/<method>_vit_tiny_epoch_N.pt`
- Isolated results: `logs/results_table_vit_<method>.csv`
- Isolated smoke viz: `logs/figures/<method>_vit_smoke_tsne.png`
- Projection head input dim: `backbone.embed_dim` (reads 192 at runtime — DO NOT hardcode)
- The agent MUST NOT touch any ResNet-18 files or checkpoints

Skill files to create:
- `.agents/skills/ssl-simclr-vit-agent.md`
- `.agents/skills/ssl-mocov2-vit-agent.md`
- `.agents/skills/ssl-byol-vit-agent.md`

Provide the user with THREE 3-line spawn prompts (matching Rule C).
Stop and wait for all three agents to complete their partial gates.

### 3. Phase 2b Merge Gate & Verification
When all 3 agents have passed their partial gates:
1. Generate the **Phase 2b Merge Gate Checklist**:
   - `checkpoints/simclr_vit_tiny_epoch_N.pt`, `mocov2_vit_tiny_epoch_N.pt`, `byol_vit_tiny_epoch_N.pt` all exist.
   - All 3 KNN CSVs (`logs/results_table_vit_<method>.csv`) exist and contain 3 rows each.
   - All 3 smoke viz PNGs exist in `logs/figures/`.
   - `get_encoder(method, checkpoint_path)` loads ViT-Tiny weights correctly (output dim 192).
2. Present checklist to the user.
3. When confirmed, write `logs/phase-2b-handoff.md`.
4. Output: `"Phase 2b complete. Notify the Global Orchestrator. Phase 3b can now begin."`
