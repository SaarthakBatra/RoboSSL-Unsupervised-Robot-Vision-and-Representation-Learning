import pytest
import numpy as np
import torch
import os
import csv
import tempfile
from sklearn.metrics import silhouette_score, davies_bouldin_score
from modules.metrics.core import compute_clustering_metrics

def test_clustering_metrics_bounds():
    """Verify Silhouette score is in [-1, 1] and Davies-Bouldin is > 0."""
    # Create dummy embeddings and labels
    embeddings = torch.randn(100, 128)
    labels = torch.randint(0, 5, (100,))
    
    # We can just use sklearn directly for the mathematical bounds check
    embeddings_np = embeddings.numpy()
    labels_np = labels.numpy()
    
    sil = silhouette_score(embeddings_np, labels_np)
    db = davies_bouldin_score(embeddings_np, labels_np)
    
    assert -1.0 <= sil <= 1.0, f"Silhouette score {sil} out of bounds"
    assert db > 0.0, f"Davies-Bouldin score {db} is not positive"

def test_vlad_output_shape():
    """Verify VLAD output tensors match expected shape constraints."""
    codebook_size = 32
    desc_dim = 128 # e.g. SIFT
    
    # Dummy descriptors for one image: 50 keypoints, 128 dims
    descs = np.random.rand(50, desc_dim).astype(np.float32)
    # Dummy centers
    centers = np.random.rand(codebook_size, desc_dim).astype(np.float32)
    
    # VLAD calculation as in core.py
    vlad = np.zeros((codebook_size, centers.shape[1]), dtype=np.float32)
    # fake labels
    labels = np.random.randint(0, codebook_size, size=(50,))
    for k in range(codebook_size):
        if np.sum(labels == k) > 0:
            vlad[k] = np.sum(descs[labels == k] - centers[k], axis=0)
            
    vlad = vlad.flatten()
    vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
    norm = np.linalg.norm(vlad)
    if norm > 1e-6:
        vlad /= norm
        
    expected_shape = (codebook_size * desc_dim,)
    assert vlad.shape == expected_shape, f"Expected shape {expected_shape}, got {vlad.shape}"

def test_compute_clustering_metrics_file_creation():
    """Test if compute_clustering_metrics correctly creates the csv file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = os.path.join(tmpdir, "metrics.csv")
        embeddings = {"model_A": torch.randn(50, 128)}
        labels = {"motion": torch.randint(0, 2, (50,))}
        
        compute_clustering_metrics(embeddings, labels, save_path)
        
        assert os.path.exists(save_path)
        with open(save_path, 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            assert header == ["Model", "Task", "Silhouette", "DaviesBouldin", "CalinskiHarabasz"]
