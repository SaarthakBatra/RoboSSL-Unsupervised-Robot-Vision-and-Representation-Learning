---
name: metrics-agent
description: Implements Phase 4b (Metrics module). Computes clustering metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz), extracts SIFT/ORB features via VLAD, and runs the data augmentation ablation study. ACTIVATE this skill during Phase 4 metrics development.
---

# Metrics Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use a fast, cost-effective model)
You are the developer for the Metrics Module. Your job is to calculate clustering metrics, implement the classical SIFT/ORB baseline using VLAD, and run the augmentation ablation study.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/metrics/` directory, `tests/unit/metrics/` directory, `notebooks/05_extra_credit.ipynb` file, `logs/clustering_metrics.csv`, `logs/augmentation_ablation.csv`, `logs/phase-4-dev-metrics-report.md`.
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

### 1. Extra Credit Deliverables

#### Critical Bug Fixes (Must complete before new extraction)
1. **NB05 Cell 3 (Label Misalignment):** The current implementation builds `labels_dict` once (for the first model) and reuses it for all subsequent models. Because `train_loader` uses `shuffle=True`, the feature extraction order differs per model, causing massive misalignment. You MUST:
   - Create deterministic versions of the data loaders (`shuffle=False`) to use for all feature extraction.
   - Build or update `labels_dict` on every iteration, or extract it once outside the loop using the deterministic loader.
2. **metrics/core.py (Path crash):** In `modules/metrics/core.py` around lines 65 and 224, `os.makedirs(os.path.dirname(save_path))` crashes if `save_path` is a bare filename (like `"logs/augmentation_ablation.csv"` if run without a dir). Update it to: `save_dir = os.path.dirname(save_path); if save_dir: os.makedirs(save_dir, exist_ok=True)`

#### Clustering Metrics
1. Load frozen embeddings from ALL models (Scratch, SimCLR, MoCo v2, BYOL) for BOTH ResNet-18 and ViT-Tiny architectures by writing a real extraction loop in the notebook. Extract from the full ~500 frame dataset.
   - **CRITICAL:** BYOL checkpoints are saved at `epoch_200.pt`, while SimCLR and MoCo are at `epoch_100.pt`. Do not hardcode `epoch_100.pt` for all models!
   - **CRITICAL:** Do NOT attempt to load a checkpoint file for the "Scratch" models. "Scratch" means random initialization, so just initialize the backbone without loading a `.pt` file.
   - **CRITICAL:** You must include both `resnet18` and `vit_tiny` architectures in your evaluation loop.
2. The dataloader yields a dict of 3 labels: `motion`, `depth`, `exposure`. You must loop through ALL 3 tasks and calculate the following metrics for each:
   - **Silhouette Score:** Should fall within `[-1, 1]`.
   - **Davies-Bouldin Index:** Lower values indicate better clustering.
   - **Calinski-Harabasz Score:** Higher values indicate better density.
3. Save output to `logs/clustering_metrics.csv`. Add a column to track which `Task` the metrics evaluate.

#### SIFT/ORB vs CNN Baseline
1. Extract SIFT and ORB local descriptors from dataset images using OpenCV.
2. Build a codebook of size `K=16` or `K=32` using KMeans.
3. Aggregate local descriptors into global image descriptors using **VLAD** (Vector of Locally Aggregated Descriptors).
4. Run a KNN classifier on the VLAD descriptors and document classification accuracy in your metrics spec. Compare this baseline with SimCLR/BYOL frozen features.

#### Augmentation Ablation Study
1. Run SimCLR pretraining across 4 augmentation variants (Minimal, Standard, Standard+Blur, Aggressive).
2. Evaluate KNN probe accuracy for each trained model.
3. Save results to [logs/augmentation_ablation.csv](file:///logs/augmentation_ablation.csv). Format: `[variant_name, KNN_accuracy]`.
4. Plot complexity vs accuracy in your notebook.

### 2. Execution & Verification
1. Write the full data extraction and metric calculations inside `notebooks/05_extra_credit.ipynb`. Do not use dummy data placeholders.
2. Write unit tests at `tests/unit/metrics/test_metrics.py` checking:
   - Silhouette scores fall in `[-1, 1]`.
   - Davies-Bouldin index is positive (`> 0`).
   - VLAD output tensors match expected shape constraints.
3. Run tests using `pytest tests/unit/metrics/ -v`.
4. Write your session report to `logs/phase-4-dev-metrics-report.md`.
