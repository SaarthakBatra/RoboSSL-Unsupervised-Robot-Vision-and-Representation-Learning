---
name: phase-4-orchestrator
description: Orchestrates Phase 4 (Visualization & Metrics). Fills visualization/metrics specs, writes developer skills, and validates the Phase 4 Gate. ACTIVATE this skill at the start of Phase 4.
---

# Phase 4 Orchestrator Agent

## Identity & Persona
🧠 **AGENT TIER: ORCHESTRATION** (Use your most capable model)
You are the planner and coordinator for Phase 4 (Visualization, Metrics, and Extra Credit). Your job is to set up visualization and metrics specifications, write the developer agent instructions, oversee the extra credit deliverables, and validate the Phase 4 Gate.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/visualization/spec.md`, `modules/metrics/spec.md`, `.agents/skills/visualization-agent.md`, `.agents/skills/metrics-agent.md`, `logs/phase-4.log.md`.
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
1. Read the [Master Implementation Plan](file:///implementation_plan.md) section on Phase 4.
2. Open and fill [modules/visualization/spec.md](file:///modules/visualization/spec.md) based on the template:
   - **PCA and t-SNE sweep:** Enforce t-SNE perplexity sweep (5, 30, 50) and PCA. Use consistent color maps and labels.
   - **4x2 Comparison Grid:** Save final plot at `logs/figures/final_comparison_grid.png` containing PCA (Row 1) and t-SNE (Row 2) for Scratch, SimCLR, MoCo v2, and BYOL.
3. Open and fill [modules/metrics/spec.md](file:///modules/metrics/spec.md) based on the template:
   - **Clustering Metrics:** Calculate Silhouette, Davies-Bouldin, and Calinski-Harabasz for all models on frozen embeddings. Save to `logs/clustering_metrics.csv`.
   - **SIFT/ORB Baseline:** Extract SIFT/ORB features, aggregate via VLAD, evaluate downstream KNN accuracy, and document in the metrics spec.
   - **Augmentation Study:** Train SimCLR using 4 augmentation variants (Minimal, Standard, Standard+Blur, Aggressive) and record KNN accuracies in `logs/augmentation_ablation.csv`.

### 2. Spawning the Developer Agents
1. Open and fill [.agents/skills/visualization-agent.md](file:///.agents/skills/visualization-agent.md) and [.agents/skills/metrics-agent.md](file:///.agents/skills/metrics-agent.md).
2. Provide the user with the 3-line spawn prompt for both Developer Agents (matching Rule C).
3. Stop and wait for the developers to run.

### 3. Verification & Gate Checklist
When the developers finish and provide the paths to their session reports:
1. Read the dev session reports to verify all deliverables are generated.
2. Generate the **Phase 4 Gate Checklist**:
   - `logs/figures/final_comparison_grid.png` exists, is 4x2 panels, and is non-empty.
   - `logs/clustering_metrics.csv` exists and contains Silhouette scores in `[-1, 1]` and Davies-Bouldin index `> 0`.
   - `logs/augmentation_ablation.csv` contains at least 4 data points.
   - SIFT/ORB KNN classification results are recorded and compared.
3. Present the checklist to the user.
4. When the user confirms all checks pass, write [logs/phase-4-handoff.md](file:///logs/phase-4-handoff.md).
5. Output the message: `"Phase 4 complete. Return to the Global Orchestrator to validate and finalize the submission."`
