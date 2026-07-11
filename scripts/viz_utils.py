import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import logging

logger = logging.getLogger(__name__)

def plot_embeddings(embeddings: np.ndarray, labels: np.ndarray, method: str = 'tsne', save_path: str = None):
    """Plot PCA or t-SNE embeddings."""
    logger.info("🔄 [Visualization] plot_embeddings: Starting...")
    try:
        if method == 'pca':
            reducer = PCA(n_components=2)
        else:
            reducer = TSNE(n_components=2, perplexity=min(30, max(5, len(embeddings)//3)))
            
        proj = reducer.fit_transform(embeddings)
        
        plt.figure(figsize=(8, 6))
        scatter = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap='tab10', alpha=0.7)
        plt.colorbar(scatter)
        plt.title(f"Embeddings visualized with {method.upper()}")
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path)
            
        plt.close()
        logger.info("✅ [Visualization] plot_embeddings: Done.")
    except Exception as e:
        logger.error("❌ [Visualization] plot_embeddings: Failed — %s", e, exc_info=True)
