---
name: phase-2-orchestrator
description: Orchestrates Phase 2 (SSL module). Fills modules/ssl/spec.md, writes ssl-agent.md, enforces parallel vertical slices training, and validates the Phase 2 Gate. ACTIVATE this skill at the start of Phase 2.
---

# Phase 2 Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 2 (SSL Module). Your job is to set up the SSL design specifications, write the developer agent instructions, enforce parallel vertical-slice training (SimCLR -> MoCo v2 -> BYOL), and validate the Phase 2 Gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/ssl/spec.md`, `modules/ssl/graph.md`, `modules/ssl/README.md`, `.agents/skills/ssl-agent.md`, `logs/phase-2.log.md`.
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
1. Read the [Master Implementation Plan](file:///implementation_plan.md) section on Phase 2.
2. Open and fill [modules/ssl/spec.md](file:///modules/ssl/spec.md) based on the template:
   - **Method Architectures:** Define projection heads, loss types (NT-Xent and BYOL loss), and parameters for SimCLR, MoCo v2, and BYOL. Enforce that projection heads are owned by the SSL module, not the backbone trunk.
   - **Strict Parallel Execution:** Instruct the developers that NO files can be shared. Each method must have isolated train scripts, isolated modules, and isolated `results_table_<method>.csv` files.
   - **Visualization Hook:** Instruct usage of `scripts/viz_utils.py` for per-method smoke visualizations.

### 2. Spawning the Developer Agents
1. Create and fill THREE distinct developer instruction files:
   - [.agents/skills/ssl-simclr-agent.md](file:///.agents/skills/ssl-simclr-agent.md)
   - [.agents/skills/ssl-mocov2-agent.md](file:///.agents/skills/ssl-mocov2-agent.md)
   - [.agents/skills/ssl-byol-agent.md](file:///.agents/skills/ssl-byol-agent.md)
2. Provide the user with THREE distinct 3-line spawn prompts (matching Rule C) so they can start the three Dev Agents in parallel.
3. Stop and wait for the developers to run. When the FIRST developer passes its partial Phase Gate, you must notify the Global Orchestrator immediately so Phase 3 can begin in parallel.

### 3. Verification & Gate Checklist
When the developer agent finishes and provides the path to `logs/phase-2-dev-ssl-report.md`:
1. Read the dev session report to verify all vertical slices completed.
2. Generate the **Phase 2 Gate Checklist**:
   - `pytest tests/unit/ssl/ -v` passes.
   - Checkpoints exist: `checkpoints/{simclr,mocov2,byol}_resnet18_epoch_N.pt`.
   - Embeddings loaded via `get_encoder()` are finite and L2-normalized.
   - Check that `results_table.csv` is populated with KNN probe accuracies for SimCLR, MoCo v2, and BYOL, and that all are `> 0.20` (random chance).
   - Smoke visualization PNGs exist in `logs/figures/` for each method.
3. Present the checklist to the user.
4. When the user confirms all checks pass, write [logs/phase-2-handoff.md](file:///logs/phase-2-handoff.md).
5. Output the message: `"Phase 2 complete. Return to the Global Orchestrator to validate and transition to Phase 3."`
