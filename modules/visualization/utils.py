"""
Visualization Utilities Module.

Provides standard dimensionality reduction functions (PCA and t-SNE) wrapped 
with consistent error handling and deterministic seeds.
"""

import logging
from typing import Tuple, Optional
import torch
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from modules.visualization.config import VisualizationConfig

logger = logging.getLogger(__name__)

def get_2d_pca(embeddings: torch.Tensor) -> Optional[np.ndarray]:
    """
    Computes a 2D Principal Component Analysis (PCA) projection of the given embeddings.
    
    Args:
        embeddings (torch.Tensor): High-dimensional features Tensor[N, D].
        
    Returns:
        np.ndarray: 2D projected coordinates of shape [N, 2], or None if computation fails.
    """
    logger.info("🔄 [Visualization] get_2d_pca: Starting...")
    try:
        config = VisualizationConfig()
        pca = PCA(n_components=2, random_state=config.random_seed)
        X = embeddings.numpy()
        X_pca = pca.fit_transform(X)
        logger.info("✅ [Visualization] get_2d_pca: Done.")
        return X_pca
    except Exception as e:
        logger.error("❌ [Visualization] get_2d_pca: Failed — %s", e, exc_info=True)
        return None

def get_2d_tsne(embeddings: torch.Tensor, perplexity: int = 30) -> Optional[np.ndarray]:
    """
    Computes a 2D t-Distributed Stochastic Neighbor Embedding (t-SNE) projection.
    
    Args:
        embeddings (torch.Tensor): High-dimensional features Tensor[N, D].
        perplexity (int): The perplexity parameter controlling the balance between 
                          local and global aspects of the data.
                          
    Returns:
        np.ndarray: 2D projected coordinates of shape [N, 2], or None if computation fails.
    """
    logger.info("🔄 [Visualization] get_2d_tsne: Starting (perplexity=%d)...", perplexity)
    try:
        config = VisualizationConfig()
        # Prevent TSNE errors by ensuring perplexity is strictly less than the number of samples.
        n_samples = embeddings.size(0)
        eff_perplexity = min(perplexity, max(1, n_samples - 1))
        
        tsne = TSNE(n_components=2, perplexity=eff_perplexity, random_state=config.random_seed)
        X = embeddings.numpy()
        X_tsne = tsne.fit_transform(X)
        logger.info("✅ [Visualization] get_2d_tsne: Done.")
        return X_tsne
    except Exception as e:
        logger.error("❌ [Visualization] get_2d_tsne: Failed — %s", e, exc_info=True)
        return None
