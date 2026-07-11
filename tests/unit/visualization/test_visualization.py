import os
import torch
import pytest

from modules.visualization import create_comparison_grid, create_ablation_grid, plot_tsne_sweep

def test_create_comparison_grid():
    """Verify create_comparison_grid handles input shapes and saves plot."""
    n_samples = 10
    resnet_embs = {
        "Scratch": torch.randn(n_samples, 512),
        "SimCLR": torch.randn(n_samples, 512),
        "MoCo v2": torch.randn(n_samples, 512),
        "BYOL": torch.randn(n_samples, 512)
    }
    labels = torch.randint(0, 5, (n_samples,))
    save_path = "logs/figures/test_resnet18_comparison_grid.png"
    
    # Remove if exists from previous tests
    if os.path.exists(save_path):
        os.remove(save_path)
        
    create_comparison_grid(resnet_embs, labels, save_path, tsne_perplexity=2)
    assert os.path.exists(save_path), "Comparison grid was not saved."

def test_create_ablation_grid():
    """Verify create_ablation_grid handles input shapes and saves plot."""
    n_samples = 10
    resnet_embs = torch.randn(n_samples, 512)
    vit_embs = torch.randn(n_samples, 192)
    labels = torch.randint(0, 5, (n_samples,))
    save_path = "logs/figures/test_backbone_ablation_grid.png"
    
    # Remove if exists from previous tests
    if os.path.exists(save_path):
        os.remove(save_path)
        
    create_ablation_grid(resnet_embs, vit_embs, labels, save_path, tsne_perplexity=2)
    assert os.path.exists(save_path), "Ablation grid was not saved."

def test_plot_tsne_sweep():
    """Verify plot_tsne_sweep handles input shapes and saves multiple plots."""
    n_samples = 10
    embs = torch.randn(n_samples, 512)
    labels = torch.randint(0, 5, (n_samples,))
    save_prefix = "logs/figures/test_sweep"
    perplexities = (2, 5)
    
    plot_tsne_sweep(embs, labels, save_prefix, perplexities=perplexities)
    
    for p in perplexities:
        save_path = f"{save_prefix}_perp_{p}.png"
        assert os.path.exists(save_path), f"t-SNE sweep plot for perplexity {p} was not saved."
