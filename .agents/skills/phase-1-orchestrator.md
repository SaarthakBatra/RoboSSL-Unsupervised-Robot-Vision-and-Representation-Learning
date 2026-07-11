---
name: phase-1-orchestrator
description: Orchestrates Phase 1 (Data module). Fills modules/data/spec.md, writes data-agent.md, and validates the Phase 1 Gate. ACTIVATE this skill at the start of Phase 1.
---

# Phase 1 Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 1 (Data Module). Your job is to set up data specifications, write the developer agent instructions, enforce dataset constraints (including the hard cap of <=500 labeled frames), and validate the Phase 1 Gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/data/spec.md`, `modules/data/graph.md`, `modules/data/README.md`, `.agents/skills/data-agent.md`, `logs/phase-1.log.md`.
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
1. Read the [Master Implementation Plan](file:///implementation_plan.md) section on Phase 1.
2. Open and fill [modules/data/spec.md](file:///modules/data/spec.md) based on the template:
   - **TUM Data Extraction:** Uniform temporal stride to extract <=500 frames.
   - **Auto-labeling:** Laplacian variance (blur) + pose distance translation (TUM ground truth) to 5 classes.
   - **Jupyter Review Widget:** 3x3 grid display, keyboard mappings (0-4 to reassign, Enter to confirm, S to flag/skip).
   - **Hard Cap:** Assert `len(reviewed_labels.csv) <= 500`.
   - **DataLoader Config:** Unlabeled loader (shape `[B, 2, 3, 224, 224]` for SSL pairs), labeled splits (70/15/15 splits, shape `[B, 3, 224, 224]`).
   - **Shared Utility:** `scripts/viz_utils.py` for t-SNE/PCA projection.
   - **Embedding Sanity Check:** Plot untrained ResNet-18 embeddings as a pipeline sanity plot.
3. Open and fill [modules/data/graph.md](file:///modules/data/graph.md) showing data pipeline stages.

### 2. Spawning the Developer Agent
1. Open and fill the developer instructions file at [.agents/skills/data-agent.md](file:///.agents/skills/data-agent.md). Detail all requirements.
2. Provide the user with the 3-line spawn prompt for the Data Developer Agent (matching Rule C).
3. Stop and wait for the developer to run.

### 3. Verification & Gate Checklist
When the developer agent finishes and provides the path to `logs/phase-1-dev-data-report.md`:
1. Read the dev session report to verify all tasks completed.
2. Generate the **Phase 1 Gate Checklist**:
   - `pytest tests/unit/data/ -v` passes.
   - **Assert** `len(reviewed_labels.csv) <= 500`.
   - Verify `logs/figures/embedding_sanity_tsne.png` exists and is non-empty.
   - E2E smoke test runs and passes (`python tests/e2e/smoke_test.py`).
3. Present the checklist to the user.
4. When the user confirms all checks pass, write [logs/phase-1-handoff.md](file:///logs/phase-1-handoff.md).
5. Output the message: `"Phase 1 complete. Return to the Global Orchestrator to validate and transition to Phase 2."`
