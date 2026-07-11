---
module_id: visualization
phase: 4
status: complete
depends_on: [backbone, ssl, finetune]
agent_tier: development
---

# Specification — Visualization Module

> **Owner:** Visualization Developer Agent
> **Status:** IN_PROGRESS
> **Description:** Evaluates feature embeddings visually using t-SNE (perplexity sweeps 5, 30, 50) and PCA, compiling the 4x2 final comparison grid plot.

---

## 1. Inputs
- **embeddings:** Extracted latent tensors from Scratch, SimCLR, MoCo v2, and BYOL encoders for BOTH ResNet-18 and ViT-Tiny. Must extract dense representations (all ~500 frames).
- **labels:** Dataset ground truth pseudo-classes (0-4) for Motion, Depth, and Exposure.

---

## 2. Outputs
- **9 final_comparison_grid images:** Saved in `logs/figures/` (resnet18 grid, vit_tiny grid, backbone ablation grid, each plotted across the 3 tasks).

---

## 3. Interface Contract

```python
from modules.visualization import create_comparison_grid, create_ablation_grid, plot_tsne_sweep

def create_comparison_grid(
    embeddings_dict: dict[str, torch.Tensor],
    labels: torch.Tensor,
    save_path: str,
    tsne_perplexity: int = 30
) -> None:
    """
    Generates and saves a 4x2 comparison grid containing PCA (top) and t-SNE (bottom) 
    projections for Scratch, SimCLR, MoCo v2, and BYOL for a single backbone and single label set.
    """
    pass

def create_ablation_grid(
    resnet_embs: torch.Tensor,
    vit_embs: torch.Tensor,
    labels: torch.Tensor,
    save_path: str,
    tsne_perplexity: int = 30
) -> None:
    """
    Generates and saves a 2x2 comparison grid for the best model (BYOL).
    Columns: ResNet-18 | ViT-Tiny. Rows: PCA | t-SNE.
    """
    pass

def plot_tsne_sweep(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    save_prefix: str,
    perplexities: tuple[int, ...] = (5, 30, 50)
) -> None:
    """
    Runs a t-SNE perplexity sweep on a given set of embeddings and saves 
    individual plots for each perplexity value.
    """
    pass
```

---

## 4. Configuration

```python
from dataclasses import dataclass

@dataclass
class VisualizationConfig:
    random_seed: int = 42
    color_map: str = "tab10"
    tsne_perplexities: tuple = (5, 30, 50)
    save_dir: str = "logs/figures"
```

---

## 5. Error Registry
*Empty.*

---

## 6. Decisions Log
### [2026-07-10] Label Looping and Utility Placement
- **Options:** Handle looping inside visualization functions vs. handle looping externally in notebook | Place `viz_utils.py` in `scripts/` vs `modules/visualization/utils.py`
- **Chosen:** Handle looping externally; place utilities in `modules/visualization/utils.py`
- **Reason:** Keeps the API contract simple (single label tensor per call) and strictly follows project coding standards for module encapsulation.
- **Impact:** The inference notebook (`04_visualization.ipynb`) will iterate over label keys and call visualization functions sequentially.

### [2026-07-10] Embedding Extraction Loop (Sequential vs. Simultaneous)
- **Options:** Extract embeddings for all 8 models simultaneously (single data pass) | Run sequentially model-by-model
- **Chosen:** Run sequentially model-by-model
- **Reason:** To prevent out-of-memory (OOM) issues on the GPU. Holding 8 ResNet-18/ViT-Tiny models in VRAM concurrently is risky. With only ~500 images, the I/O bottleneck of reading the dataset 8 times is negligible compared to the memory overhead.
- **Impact:** The `04_visualization.ipynb` notebook must iterate through each model, load the checkpoint, extract features, store them on CPU, and then delete/free the model before loading the next.

---

## 7. Usage Examples
```python
import torch
from modules.visualization import create_comparison_grid, plot_tsne_sweep

# Example: Generate comparison grid
embs_dict = {
    "Scratch": torch.randn(500, 512),
    "BYOL": torch.randn(500, 512)
}
labels = torch.randint(0, 5, (500,))

create_comparison_grid(
    embeddings_dict=embs_dict,
    labels=labels,
    save_path="logs/figures/example_grid.png",
    tsne_perplexity=30
)

# Example: Run t-SNE sweep
plot_tsne_sweep(
    embeddings=embs_dict["BYOL"],
    labels=labels,
    save_prefix="logs/figures/sweep_example",
    perplexities=(5, 30, 50)
)
```
