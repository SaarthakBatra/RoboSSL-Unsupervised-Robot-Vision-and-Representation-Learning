"""
Visualization Configuration Module.

Stores global configuration parameters for plotting, projection, and figure generation.
"""

from dataclasses import dataclass

@dataclass
class VisualizationConfig:
    """
    Configuration parameters for embedding visualizations (PCA, t-SNE).
    
    Attributes:
        random_seed (int): Seed for deterministic projections (PCA and t-SNE).
        color_map (str): Matplotlib colormap to use for class labels (default: "tab10").
        tsne_perplexities (tuple): Default perplexities to sweep over during detailed t-SNE analysis.
        save_dir (str): Base directory where all figures and plots will be saved.
    """
    random_seed: int = 42
    color_map: str = "tab10"
    tsne_perplexities: tuple = (5, 30, 50)
    save_dir: str = "logs/figures"
