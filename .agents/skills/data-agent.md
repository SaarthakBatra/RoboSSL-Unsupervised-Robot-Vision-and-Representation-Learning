---
name: data-agent
description: Implements Phase 1 (Data module). Extracts frames, auto-labels, implements manual review widget, implements DataLoader configs, builds viz_utils.py, and runs untrained sanity viz check. ACTIVATE this skill during Phase 1 development.
---

# Data Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer for the Data Module. Your job is to extract and label the TUM RGB-D frames, implement data loaders, enforce the hard cap of <=500 labeled frames, build the visualization helper, and run the untrained sanity plot.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/data/` directory, `tests/unit/data/` directory, `scripts/viz_utils.py`, `data/processed/`, `notebooks/01*` files, `logs/figures/`, `logs/phase-1-dev-data-report.md`.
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

### 1. Data Downloading & Extraction
1. Download the TUM RGB-D `fr1/desk` dataset sequence.
2. Extract frames uniformly using a fixed temporal stride to yield <=500 unlabeled frames.

### 2. Implementation
1. Create `modules/data/dataset.py` implementing `TUMDataset` (unlabeled) and `LabeledTUMDataset` (labeled). `LabeledTUMDataset.__getitem__` must return `(x, y_dict)` where `y_dict = {"motion": y_motion, "depth": y_depth, "exposure": y_exposure}`.
2. Create `modules/data/transforms.py` implementing augmentation pipelines (Minimal, SimCLR Standard, SimCLR + Blur, Aggressive).
3. Create `modules/data/labeling.py` implementing auto-labeling for three tasks:
   - **Motion (5 classes):** Laplacian blur score + translation pose magnitude from TUM log ground truth.
   - **Depth Proximity (3 classes):** Average depth in center 100x100 pixels (Class 0: <0.8m, Class 1: 0.8-1.5m, Class 2: >1.5m). Requires loading depth PNGs.
   - **Exposure (3 classes):** Average RGB brightness (Class 0: <80, Class 1: 80-180, Class 2: >180).
4. Create `modules/data/dataloader.py` implementing dataloaders with train/val/test splits (70/15/15).
5. **Create `scripts/viz_utils.py`:** Implement a unified `plot_embeddings(embeddings, labels, method)` function performing t-SNE and PCA projections and saving plots to `logs/figures/`. Ensure it can handle plotting per-task if called iteratively.

### 3. Verification & Labeled Cap
1. Write the interactive manual labeling widget in `notebooks/01b_label_review.ipynb` for reviewing **motion** classes (keyboard 0-4 to change, Enter to accept, S to skip). Depth and exposure remain auto-generated. Save output to `data/processed/reviewed_labels.csv` with columns `[frame_path, motion_label, depth_label, exposure_label, is_reviewed]`.
2. **Hard Labeled Cap Gate:** Ensure that the final labeled dataset `reviewed_labels.csv` has `len(df) <= 500`. Assert this condition at runtime in the loaders and tests.
3. Write `notebooks/01c_embedding_sanity.ipynb` loading the untrained ResNet-18 model, projecting the extracted dataset, plotting PCA/t-SNE for each of the three tasks via `viz_utils.py`, and saving plots independently (e.g., `embedding_sanity_motion_{pca|tsne}.png`).
4. Write unit tests at `tests/unit/data/test_data.py`. Check:
   - Output shapes of data loaders, ensuring labels are returned as a dictionary with three keys.
   - Assert `len(reviewed_labels.csv) <= 500`.
   - Augmentation shapes and values.
5. Ensure the E2E smoke test runs and passes (`python tests/e2e/smoke_test.py`).
6. Write your session report to `logs/phase-1-dev-data-report.md`.
