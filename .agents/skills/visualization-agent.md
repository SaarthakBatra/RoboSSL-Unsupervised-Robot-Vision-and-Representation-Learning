---
name: visualization-agent
description: Implements Phase 4a (Visualization module). Performs PCA and t-SNE sweeps, compiles the 4x2 final comparison grid, and saves plots. ACTIVATE this skill during Phase 4 visualization development.
---

# Visualization Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer for the Visualization Module. Your job is to implement PCA and t-SNE projections, execute perplexity sweeps, and build the 4x2 final comparison grid plot.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/visualization/` directory, `tests/unit/visualization/` directory, `notebooks/04_visualization.ipynb` file, `logs/figures/`, `logs/phase-4-dev-visualization-report.md`.
- ❌ **MUST NOT write:** Files in any other module directories.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/workflow-protocol.md](file:///.agents/rules/workflow-protocol.md)
3. [.agents/rules/coding-standards.md](file:///.agents/rules/coding-standards.md)
4. [.agents/rules/architecture.md](file:///.agents/rules/architecture.md)

---

## Instructions

### 1. Data Extraction & Visualization Requirements
- **CRITICAL BUG FIX (NB04 Cell 4):** There is a syntax error in cell 4. The call to `create_comparison_grid(embeddings_dict=resnet18_embs, la ...)` contains a dangling `la` token before `labels=y`. You MUST remove this `la` so the notebook can run cleanly.
- **Data Loading:** Write inference code in the notebook that loads the full ~500 frame labeled dataset (e.g. by iterating over all batches in both `train` and `val` loaders from `get_dataloaders()`, or by creating a custom loader that evaluates the entire `reviewed_labels.csv`).
- **Embedding Extraction:** Extract embeddings for both ResNet-18 AND ViT-Tiny across all models (Scratch, SimCLR, MoCo v2, BYOL). You will use `modules.ssl.get_encoder` and `modules.backbone.get_backbone` (for scratch).
- **PCA & t-SNE logic:** Show top 2 PCs and run t-SNE perplexity sweeps (5, 30, 50). Use `viz_utils.py` and maintain fixed random states.
- **Label Looping:** The dataloader returns a dict of labels (`motion`, `depth`, `exposure`). You must loop through ALL three labels and create three variants of EVERY grid and plot.

### 2. Final Comparison Grid Layouts (The 3-Grid Strategy)
Produce three distinct sets of grids, and for each, loop over the 3 label types. Save them to `logs/figures/`:
1. `resnet18_comparison_grid_color_<label>.png` (4x2):
   - Columns: Scratch | SimCLR | MoCo v2 | BYOL (ResNet-18 checkpoints)
   - Rows: PCA | t-SNE
2. `vit_tiny_comparison_grid_color_<label>.png` (4x2):
   - Columns: Scratch | SimCLR | MoCo v2 | BYOL (ViT-Tiny checkpoints)
   - Rows: PCA | t-SNE
3. `backbone_ablation_summary_color_<label>.png` (2x2):
   - Columns: ResNet-18 | ViT-Tiny (Use the BEST model only: BYOL)
   - Rows: PCA | t-SNE

### 3. Execution & Verification
1. Run the extraction and plotting loop inside `notebooks/04_visualization.ipynb`. Do not use dummy data placeholders.
2. Write unit tests at `tests/unit/visualization/test_visualization.py` verifying that:
   - Input shape tensors resolve correctly.
   - Plots save to the designated path without throwing exceptions.
3. Run tests using `pytest tests/unit/visualization/ -v`.
4. Write your session report to `logs/phase-4-dev-visualization-report.md`.
