---
name: phase-3-orchestrator
description: Orchestrates Phase 3 (Finetune module). Fills modules/finetune/spec.md, writes 4 isolated evaluator agent skill files, and validates the Phase 3 Gate. ACTIVATE this skill at the start of Phase 3.
---

# Phase 3 Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 3 (Finetune Module). Your job is to design the evaluation specifications, write 4 distinct developer agent instruction files (one per model), and validate the Phase 3 Merge Gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/finetune/spec.md`, `modules/finetune/graph.md`, `modules/finetune/README.md`, `.agents/skills/finetune-simclr-agent.md`, `.agents/skills/finetune-mocov2-agent.md`, `.agents/skills/finetune-byol-agent.md`, `.agents/skills/finetune-scratch-agent.md`, `logs/phase-3.log.md`.
- ❌ **MUST NOT write:** Any Python code or Jupyter notebook cells.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/architecture.md](file:///.agents/rules/architecture.md)

---

## Workflow Instructions

### 1. Planning & Spec Setup
1. Read the [Master Implementation Plan](file:///implementation_plan.md) section on Phase 3.
2. Read [logs/results_table.csv](file:///logs/results_table.csv) to confirm existing KNN results from Phase 2.
3. Fill [modules/finetune/spec.md](file:///modules/finetune/spec.md):
   - **File Isolation Mandate:** NO shared Python files during parallel execution. Each agent writes its own isolated evaluation script and isolated results CSV.
   - **Evaluation Protocols:** Linear Probe (frozen backbone + single linear head per task) and Full Fine-tune (full backprop at LR × 0.1).
   - **Loading Interface:** Use `get_encoder(method, checkpoint_path)` from `modules/ssl` to load backbone weights. No projection heads.
   - **Results Matrix:** Final `logs/results_table.csv` must have 36 rows (4 models × 3 protocols × 3 tasks).

### 2. Spawning the Developer Agents
1. Create and fill FOUR distinct developer instruction files:
   - `.agents/skills/finetune-simclr-agent.md` — evaluates SimCLR checkpoint, writes `logs/results_table_finetune_simclr.csv`
   - `.agents/skills/finetune-mocov2-agent.md` — evaluates MoCo v2 checkpoint, writes `logs/results_table_finetune_mocov2.csv`
   - `.agents/skills/finetune-byol-agent.md` — evaluates BYOL checkpoint, writes `logs/results_table_finetune_byol.csv`
   - `.agents/skills/finetune-scratch-agent.md` — trains from random init, writes `logs/results_table_finetune_scratch.csv`
2. Provide the user with FOUR distinct 3-line spawn prompts (matching Rule C) so they can run all 4 agents in parallel.
3. Stop and wait. When the FIRST agent passes its partial gate, notify the Global Orchestrator.

### 3. Merge Gate & Verification
When all 4 developer agents have passed their partial gates:
1. Generate the **Phase 3 Merge Gate Checklist**:
   - All 4 partial CSVs exist and contain 6 rows each (2 protocols × 3 tasks).
   - `pytest tests/unit/finetune/ -v` passes.
   - All SSL accuracies > scratch baseline for both protocols.
   - Full fine-tune > linear probe for all SSL methods.
2. Present checklist to the user.
3. When confirmed, write [logs/phase-3-handoff.md](file:///logs/phase-3-handoff.md).
4. Output: `"Phase 3 complete. Return to the Global Orchestrator to validate and transition to Phase 4."`
