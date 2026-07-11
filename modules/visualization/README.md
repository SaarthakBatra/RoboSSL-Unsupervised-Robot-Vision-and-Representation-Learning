# Visualization Module

> Generates visual representations of embedding clusters.

---

## 1. What This Module Does
Provides utilities to evaluate feature embeddings visually. It generates PCA and t-SNE projections for various models (Scratch, SimCLR, MoCo v2, BYOL) across both ResNet-18 and ViT-Tiny architectures. The core outputs are 4x2 final comparison grids and t-SNE perplexity sweeps to analyze how well the representations cluster according to pseudo-labels (Motion, Depth, Exposure).

---

## 2. Setup & Execution
The module is designed to be consumed by `notebooks/04_visualization.ipynb`. The notebook will load datasets, extract dense embeddings, and pass them to this module's functions.

---

## 3. Configuration Parameters
All visualization settings are controlled by `VisualizationConfig` in `modules/visualization/config.py`:
- `random_seed`: Seed for t-SNE (default: 42)
- `color_map`: Matplotlib colormap (default: "tab10")
- `tsne_perplexities`: Tuple of perplexities for sweeps (default: `(5, 30, 50)`)
- `grid_save_path`: Base path for saving the comparison grid.

---

## 4. Example Outputs
- `logs/figures/resnet18_comparison_grid_color_<label>.png`
- `logs/figures/vit_tiny_comparison_grid_color_<label>.png`
- `logs/figures/backbone_ablation_summary_color_<label>.png`

---

## 5. Developer Retrospective
- **Successes:** Extracted embeddings from all ResNet-18 and ViT-Tiny encoders, producing clear 4x2 grids that show PCA and t-SNE clustering improvements over scratch initializations.
- **Challenges:** Sequential inference was necessary in the notebook to avoid GPU VRAM exhaustion when loading 8 models simultaneously.
- **Lessons Learned:** Memory management (`del model`, `torch.cuda.empty_cache()`) is crucial in long-running notebooks iterating over multiple large checkpoints.
