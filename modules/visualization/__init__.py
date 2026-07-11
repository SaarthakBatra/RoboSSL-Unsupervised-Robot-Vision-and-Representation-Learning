"""
Visualization Module.

Provides standard interfaces for qualitative evaluation of latent representations.
This includes plotting comparison grids (across models and backbones) and computing
t-SNE parameter sweeps.
"""

from modules.visualization.core import create_comparison_grid, create_ablation_grid, plot_tsne_sweep

__all__ = ["create_comparison_grid", "create_ablation_grid", "plot_tsne_sweep"]
