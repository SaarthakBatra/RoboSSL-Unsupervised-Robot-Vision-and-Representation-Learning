"""
Visualization Core Module.

Contains high-level plotting functions to generate the final figures used for 
qualitative analysis of the learned representations.
"""

import logging
import os
import torch
import matplotlib.pyplot as plt
from typing import Dict, Tuple

from modules.visualization.config import VisualizationConfig
from modules.visualization.utils import get_2d_pca, get_2d_tsne

logger = logging.getLogger(__name__)

def create_comparison_grid(
    embeddings_dict: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    save_path: str,
    tsne_perplexity: int = 30
) -> None:
    """
    Generates and saves a 4x2 comparison grid visualizing the representation spaces of different models.
    
    Grid Layout:
      - Columns: Scratch | SimCLR | MoCo v2 | BYOL
      - Row 1: PCA Projections
      - Row 2: t-SNE Projections
      
    Args:
        embeddings_dict (Dict[str, torch.Tensor]): Dictionary mapping model names to their feature tensors.
        labels (torch.Tensor): Ground truth cluster labels.
        save_path (str): Absolute or relative path where the grid figure will be saved.
        tsne_perplexity (int): Perplexity value to use for all t-SNE plots in the grid.
    """
    logger.info("🔄 [Visualization] create_comparison_grid: Starting...")
    try:
        config = VisualizationConfig()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        models = ["Scratch", "SimCLR", "MoCo v2", "BYOL"]
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        
        y = labels.numpy()
        
        for i, model in enumerate(models):
            if model not in embeddings_dict:
                # Clear axis if the specific baseline/model wasn't evaluated
                axes[0, i].axis('off')
                axes[1, i].axis('off')
                continue
                
            embs = embeddings_dict[model]
            
            # --- Top Row: PCA ---
            pca_coords = get_2d_pca(embs)
            if pca_coords is not None:
                axes[0, i].scatter(pca_coords[:, 0], pca_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
            axes[0, i].set_title(f"{model} - PCA")
            axes[0, i].axis('off')
            
            # --- Bottom Row: t-SNE ---
            tsne_coords = get_2d_tsne(embs, perplexity=tsne_perplexity)
            if tsne_coords is not None:
                axes[1, i].scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
            axes[1, i].set_title(f"{model} - t-SNE (p={tsne_perplexity})")
            axes[1, i].axis('off')
            
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        logger.info("✅ [Visualization] create_comparison_grid: Done. Saved to %s.", save_path)
    except Exception as e:
        logger.error("❌ [Visualization] create_comparison_grid: Failed — %s", e, exc_info=True)
        return None

def create_ablation_grid(
    resnet_embs: torch.Tensor,
    vit_embs: torch.Tensor,
    labels: torch.Tensor,
    save_path: str,
    tsne_perplexity: int = 30
) -> None:
    """
    Generates and saves a 2x2 grid comparing two backbone architectures (ResNet vs ViT) 
    using the best-performing SSL algorithm.
    
    Grid Layout:
      - Columns: ResNet-18 | ViT-Tiny
      - Row 1: PCA Projections
      - Row 2: t-SNE Projections
      
    Args:
        resnet_embs (torch.Tensor): Feature representations from the ResNet-18 backbone.
        vit_embs (torch.Tensor): Feature representations from the ViT-Tiny backbone.
        labels (torch.Tensor): Ground truth cluster labels.
        save_path (str): Path to save the resulting figure.
        tsne_perplexity (int): Perplexity for the t-SNE plots.
    """
    logger.info("🔄 [Visualization] create_ablation_grid: Starting...")
    try:
        config = VisualizationConfig()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        y = labels.numpy()
        
        # --- Column 1: ResNet-18 ---
        pca_coords = get_2d_pca(resnet_embs)
        if pca_coords is not None:
            axes[0, 0].scatter(pca_coords[:, 0], pca_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
        axes[0, 0].set_title("ResNet-18 - PCA")
        axes[0, 0].axis('off')
        
        tsne_coords = get_2d_tsne(resnet_embs, perplexity=tsne_perplexity)
        if tsne_coords is not None:
            axes[1, 0].scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
        axes[1, 0].set_title(f"ResNet-18 - t-SNE (p={tsne_perplexity})")
        axes[1, 0].axis('off')
        
        # --- Column 2: ViT-Tiny ---
        pca_coords = get_2d_pca(vit_embs)
        if pca_coords is not None:
            axes[0, 1].scatter(pca_coords[:, 0], pca_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
        axes[0, 1].set_title("ViT-Tiny - PCA")
        axes[0, 1].axis('off')
        
        tsne_coords = get_2d_tsne(vit_embs, perplexity=tsne_perplexity)
        if tsne_coords is not None:
            axes[1, 1].scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
        axes[1, 1].set_title(f"ViT-Tiny - t-SNE (p={tsne_perplexity})")
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        
        logger.info("✅ [Visualization] create_ablation_grid: Done. Saved to %s.", save_path)
    except Exception as e:
        logger.error("❌ [Visualization] create_ablation_grid: Failed — %s", e, exc_info=True)
        return None

def plot_tsne_sweep(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    save_prefix: str,
    perplexities: Tuple[int, ...] = (5, 30, 50)
) -> None:
    """
    Executes a parameter sweep over t-SNE perplexities to observe how the local/global 
    structure tradeoff affects the projected clusters. Saves individual plots.
    
    Args:
        embeddings (torch.Tensor): Feature tensor to project.
        labels (torch.Tensor): Ground truth labels for coloring.
        save_prefix (str): Directory + file prefix for saving the plots.
        perplexities (Tuple[int]): Tuple of perplexity values to iterate over.
    """
    logger.info("🔄 [Visualization] plot_tsne_sweep: Starting sweep for %s...", str(perplexities))
    try:
        config = VisualizationConfig()
        y = labels.numpy()
        
        for p in perplexities:
            tsne_coords = get_2d_tsne(embeddings, perplexity=p)
            if tsne_coords is None:
                continue
                
            plt.figure(figsize=(6, 6))
            plt.scatter(tsne_coords[:, 0], tsne_coords[:, 1], c=y, cmap=config.color_map, alpha=0.7)
            plt.title(f"t-SNE (perplexity={p})")
            plt.axis('off')
            
            save_path = f"{save_prefix}_perp_{p}.png"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
            plt.close()
            logger.info("  Saved sweep plot to %s", save_path)
            
        logger.info("✅ [Visualization] plot_tsne_sweep: Done.")
    except Exception as e:
        logger.error("❌ [Visualization] plot_tsne_sweep: Failed — %s", e, exc_info=True)
        return None
