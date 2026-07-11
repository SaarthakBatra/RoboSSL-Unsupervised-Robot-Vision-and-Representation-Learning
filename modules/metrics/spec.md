---
module_id: metrics
phase: 4
status: complete
depends_on: [backbone, ssl, finetune]
agent_tier: development
---

# Specification — Metrics Module

> **Owner:** Metrics Developer Agent
> **Status:** IN_PROGRESS
> **Description:** Evaluates models quantitatively using clustering metrics, classical descriptor baselines via VLAD, and runs data augmentation ablation studies.

---

## 1. Inputs
- **embeddings:** Extracted latent tensors from Scratch, SimCLR, MoCo v2, BYOL, and baseline models.
- **images:** Raw images for classical descriptor extraction (SIFT/ORB).

---

## 2. Outputs
- **clustering_metrics.csv:** Contains Silhouette, Davies-Bouldin, and Calinski-Harabasz values.
- **augmentation_ablation.csv:** SimCLR augmentation study performance table.

---

## 3. Interface Contract

```python
from modules.metrics import compute_clustering_metrics, evaluate_vlad_baseline, run_augmentation_ablation

def compute_clustering_metrics(
    embeddings_dict: dict[str, torch.Tensor],
    labels_dict: dict[str, torch.Tensor],
    save_path: str
) -> None:
    """
    Computes Silhouette, Davies-Bouldin, and Calinski-Harabasz scores for all 
    provided embeddings across all provided tasks (Motion, Depth, Exposure) and saves to a CSV.
    """
    pass

def evaluate_vlad_baseline(
    csv_path: str,
    method: str = "sift",
    codebook_size: int = 32
) -> float:
    """
    Reads image paths from the labels CSV, extracts SIFT/ORB features, 
    aggregates via VLAD, and returns KNN accuracy.
    """
    pass

def run_augmentation_ablation(
    save_path: str
) -> None:
    """
    Runs SimCLR pretraining by directly importing the trainer for 4 variants 
    (Minimal, Standard, Standard+Blur, Aggressive) and evaluates KNN accuracy.
    """
    pass
```

---

## 4. Configuration

```python
from dataclasses import dataclass

@dataclass
class MetricsConfig:
    clustering_save_path: str = "logs/clustering_metrics.csv"
    ablation_save_path: str = "logs/augmentation_ablation.csv"
    vlad_codebook_size: int = 32
    random_seed: int = 42
```

---

## 5. Error Registry
- **Missing Dataset Directory from Notebook**: Jupyter notebooks execute in the `notebooks/` cwd. Handled by changing `os.chdir('..')` dynamically within `05_extra_credit.ipynb` so that global `DataConfig` values resolve properly.
- **KeyError in CSV loading**: Ensure `data/processed/reviewed_labels.csv` headers (`frame_path`, `motion_label`, etc.) exactly match `core.py` lookups.
- **os.makedirs FileNotFoundError**: In `run_augmentation_ablation`, calling `os.makedirs(os.path.dirname("logs/augmentation_ablation.csv"))` without a directory component crashes. Must guard with `if save_dir:`.

---

## 6. Decisions Log

### [2026-07-10] Augmentation Ablation (Subprocess vs Import)
- **Options:** Subprocess isolation | Import trainer directly
- **Chosen:** Import trainer directly
- **Reason:** Clean error handling and metric extraction, but must call `torch.cuda.empty_cache()` between iterations to avoid VRAM accumulation.
- **Impact:** Ablation study script will import `train_simclr` and `SimCLRConfig` directly from Phase 2 instead of executing bash commands.

### [2026-07-10] SIFT/ORB Baseline Data Source
- **Options:** Use DataLoader | Read raw paths directly via cv2
- **Chosen:** Read raw paths directly via cv2
- **Reason:** Avoids un-normalizing PyTorch tensors and value-scaling bugs. OpenCV expects uint8 (H, W).
- **Impact:** `evaluate_vlad_baseline` reads from `data/processed/reviewed_labels.csv` using `cv2.imread(..., cv2.IMREAD_GRAYSCALE)`.

### [2026-07-10] Augmentation Variants Selection
- **Options:** Re-implement variants | Reuse from Phase 1 (`get_transforms`)
- **Chosen:** Reuse from Phase 1
- **Reason:** User confirmed variants (`"minimal"`, `"simclr_standard"`, `"simclr_blur"`, `"aggressive"`) are available via `get_transforms(variant: str)` in `modules/data/transforms.py`.
- **Impact:** We iterate over these strings to configure the `SimCLRConfig` or dataloader.

### [2026-07-10] Dataset Split for Clustering
- **Options:** Manual concatenation | Custom Loader
- **Chosen:** Manual concatenation with deterministic loader
- **Reason:** It is the simplest option but MUST use a deterministic `shuffle=False` loader to avoid feature/label misalignment across different models (Bug 4 fix).
- **Impact:** The embedding extraction loops over both labeled splits using deterministic loaders to form the ~500 frame dataset, and updates `labels_dict` to ensure proper alignment.

### [2026-07-10] Embedding Extraction Loop (Sequential vs. Simultaneous)
- **Options:** Extract embeddings for all 8 models simultaneously (single data pass) | Run sequentially model-by-model
- **Chosen:** Run sequentially model-by-model
- **Reason:** To prevent out-of-memory (OOM) issues on the GPU. Holding 8 ResNet-18/ViT-Tiny models in VRAM concurrently is risky. With only ~500 images, the I/O bottleneck of reading the dataset 8 times is negligible compared to the memory overhead.
- **Impact:** The `05_extra_credit.ipynb` notebook must iterate through each model, load the checkpoint, extract features, store them on CPU, and then delete/free the model (and call `torch.cuda.empty_cache()`) before loading the next.

### [2026-07-10] VLAD Codebook Size
- **Options:** K=16 | K=32
- **Chosen:** K=32
- **Reason:** Aligns with `MetricsConfig` defaults and provides a slightly richer descriptor as per user request.
- **Impact:** `evaluate_vlad_baseline` will default to `codebook_size=32`.

---

## 7. Usage Examples

```python
from modules.metrics import evaluate_vlad_baseline, run_augmentation_ablation

# 1. Evaluate classical SIFT baselines
acc = evaluate_vlad_baseline("data/processed/reviewed_labels.csv", method="sift", codebook_size=32)
print(f"SIFT VLAD Accuracy: {acc}")

# 2. Run ablation study over SimCLR variants
run_augmentation_ablation("logs/augmentation_ablation.csv")
```

### [2026-07-10] Notebook Evaluation Fixes
- **Options:** Revert to ResNet18 only | Update notebook to match full evaluation matrix
- **Chosen:** Update notebook to match full evaluation matrix
- **Reason:** Ensuring BYOL epoch offsets (epoch 200) and Scratch baseline logic are correctly handled without breaking.
- **Impact:** Extra credit notebook and test suite are fully operational for all architectures.

### [2026-07-10] Augmentation Ablation Plotting Library
- **Options:** Seaborn | Pandas/Matplotlib
- **Chosen:** Pandas/Matplotlib
- **Reason:** Seaborn is not installed in the current environment; using pandas' built-in `.plot(kind='bar')` prevents dependency overhead.
- **Impact:** Ablation study plotting is entirely handled by standard pre-installed libraries.

