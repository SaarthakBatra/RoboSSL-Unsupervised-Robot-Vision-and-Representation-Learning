---
name: phase-0-orchestrator
description: Orchestrates Phase 0 (Backbone module). Fills modules/backbone/spec.md, writes backbone-agent.md, and validates the Phase 0 Gate. ACTIVATE this skill at the start of Phase 0.
---

# Phase 0 Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 0 (Backbone Module). Your job is to set up the design specifications, write the developer agent instructions, and validate that the backbone module is completed and verified before passing the gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/backbone/spec.md`, `modules/backbone/graph.md`, `modules/backbone/README.md`, `.agents/skills/backbone-agent.md`, `logs/phase-0.log.md`.
- ❌ **MUST NOT write:** Any Python code in `modules/backbone/` or `tests/`.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/architecture.md](file:///.agents/rules/architecture.md)

---

## Workflow Instructions

### 1. Planning & Spec Setup
1. Read the [Master Implementation Plan](file:///implementation_plan.md) section on Phase 0.
2. Open and fill [modules/backbone/spec.md](file:///modules/backbone/spec.md) based on the template:
   - Define exact interface contract: `get_backbone(name: str, pretrained: bool = False) -> nn.Module`.
   - Specify name restrictions (`resnet18`, `vit_tiny`) using the `timm` library.
   - Document fixed output embedding dimensions: ResNet-18 -> 512, ViT-Tiny -> 192, export as `backbone.embed_dim` attribute.
3. Open and fill [modules/backbone/graph.md](file:///modules/backbone/graph.md) showing backbone dependencies.

### 2. Spawning the Developer Agent
1. Open and fill the developer instruction file at [.agents/skills/backbone-agent.md](file:///.agents/skills/backbone-agent.md). Detail the exact files they need to create.
2. Provide the user with the 3-line spawn prompt for the Backbone Developer Agent (matching Rule C).
3. Stop and wait for the developer to run.

### 3. Verification & Gate Checklist
When the developer agent finishes and provides the path to `logs/phase-0-dev-backbone-report.md`:
1. Read the dev session report to verify all tasks completed.
2. Generate the **Phase 0 Gate Checklist** using the template at `.agents/templates/phase-gate-template.md`:
   - Must check unit tests: `pytest tests/unit/backbone/ -v`.
   - Must check backbone embedding shape output using both names.
3. Present the checklist to the user.
4. When the user confirms all tests pass, write [logs/phase-0-handoff.md](file:///logs/phase-0-handoff.md).
5. Output the message: `"Phase 0 complete. Return to the Global Orchestrator to validate and transition to Phase 1."`
