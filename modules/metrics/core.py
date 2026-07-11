"""
Metrics Core Module

This module provides the implementation for downstream evaluation and clustering metrics.
It includes functions for:
1. Computing clustering quality metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz).
2. Generating and evaluating classical Vector of Locally Aggregated Descriptors (VLAD) baselines using SIFT/ORB.
3. Running an augmentation ablation study to measure how different contrastive transforms affect downstream accuracy.
"""

import os
import csv
import logging
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier

from .config import MetricsConfig
from modules.data.config import DataConfig
from modules.data.dataloader import get_dataloaders
from modules.ssl.simclr import SimCLR, SimCLRConfig

# Import training utilities from scripts to avoid circular dependencies
# and reuse existing NT-Xent loss and evaluation logic.
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from scripts.train_simclr import nt_xent_loss, extract_features, knn_probe
except ImportError:
    pass # Will be handled by the caller or we can inline if needed

logger = logging.getLogger(__name__)

def compute_clustering_metrics(embeddings_dict: dict[str, torch.Tensor], labels_dict: dict[str, torch.Tensor], save_path: str) -> None:
    """
    Computes clustering quality metrics for high-dimensional representations.
    
    This function calculates the Silhouette Score, Davies-Bouldin Index, and 
    Calinski-Harabasz Index to quantify how well the embedding space is organized 
    into distinct, class-pure clusters prior to any labeled fine-tuning.

    Args:
        embeddings_dict (dict[str, torch.Tensor]): Dictionary mapping model names to their (N, D) embedding tensors.
        labels_dict (dict[str, torch.Tensor]): Dictionary mapping downstream task names to their (N,) label tensors.
        save_path (str): CSV file path where the metrics will be saved.
    """
    logger.info("🔄 [metrics] Computing clustering metrics...")
    results = []
    
    for model_name, embeddings in embeddings_dict.items():
        # Ensure the embeddings are flattened to 2D (Batch, Features)
        if embeddings.dim() > 2:
            embeddings = embeddings.view(embeddings.size(0), -1)
            
        # L2 Normalize the embeddings. This is standard practice for contrastive learning 
        # features before clustering or distance calculations because the InfoNCE loss 
        # operates on cosine similarity (which is L2-normalized Euclidean distance).
        embeddings_np = F.normalize(embeddings, dim=1).numpy()
        
        for task, labels in labels_dict.items():
            labels_np = labels.numpy()
            
            # Filter out single-class or extremely skewed edge cases.
            # Clustering metrics require at least 2 distinct classes to compute distances.
            unique_labels = np.unique(labels_np)
            if len(unique_labels) < 2:
                logger.warning(f"Skipping {model_name} on {task} - only 1 class found.")
                continue
                
            # Silhouette: Measures how similar an object is to its own cluster compared to others (Higher is better, [-1, 1]).
            sil = silhouette_score(embeddings_np, labels_np)
            
            # Davies-Bouldin: Measures average 'similarity' between clusters (Lower is better, minimum 0).
            db = davies_bouldin_score(embeddings_np, labels_np)
            
            # Calinski-Harabasz: Ratio of between-cluster dispersion to within-cluster dispersion (Higher is better).
            ch = calinski_harabasz_score(embeddings_np, labels_np)
            
            results.append({
                "Model": model_name,
                "Task": task,
                "Silhouette": sil,
                "DaviesBouldin": db,
                "CalinskiHarabasz": ch
            })
            logger.info(f"✅ {model_name} | {task} -> Sil: {sil:.3f}, DB: {db:.3f}, CH: {ch:.3f}")
            
    # Ensure the target directory exists before writing
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
    # Write the collected metrics to a CSV file for downstream reporting
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["Model", "Task", "Silhouette", "DaviesBouldin", "CalinskiHarabasz"])
        writer.writeheader()
        writer.writerows(results)
    logger.info(f"✅ [metrics] Saved clustering metrics to {save_path}")

def evaluate_vlad_baseline(csv_path: str, method: str = "sift", codebook_size: int = 32) -> dict[str, float]:
    """
    Evaluates KNN accuracy using a classical descriptor VLAD baseline.
    
    This constructs a Vector of Locally Aggregated Descriptors (VLAD) representation 
    using handcrafted SIFT or ORB features. It provides a non-deep-learning 
    baseline to compare against our CNN and Transformer representations.

    Args:
        csv_path (str): Path to the `data.csv` dataset index.
        method (str, optional): The classical feature extractor to use ("sift" or "orb"). Defaults to "sift".
        codebook_size (int, optional): The number of visual words (K) for K-Means clustering. Defaults to 32.

    Returns:
        dict[str, float]: A dictionary mapping each task name to its computed KNN accuracy.
    """
    logger.info(f"🔄 [metrics] Evaluating {method.upper()} VLAD baseline (K={codebook_size})...")
    
    import pandas as pd
    df = pd.read_csv(csv_path)
    
    # Initialize the requested classical OpenCV feature detector
    if method.lower() == "sift":
        detector = cv2.SIFT_create()
    elif method.lower() == "orb":
        detector = cv2.ORB_create()
    else:
        raise ValueError(f"Unknown method: {method}")
        
    all_descriptors = []
    image_descriptors = []
    
    logger.info("Extracting classical features...")
    for idx, row in df.iterrows():
        img_path = row['frame_path']
        
        # Classical descriptors typically operate on grayscale images
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
            
        # Resize to match the standard 224x224 input used by the deep learning backbones
        img = cv2.resize(img, (224, 224))
        
        # Detect keypoints and compute descriptor vectors
        kps, descs = detector.detectAndCompute(img, None)
        
        if descs is not None:
            if method.lower() == "orb":
                descs = descs.astype(np.float32) # Scikit-Learn KMeans requires float32 inputs
            all_descriptors.append(descs)
            image_descriptors.append(descs)
        else:
            # Fallback for images where the detector finds zero keypoints
            dim = 128 if method.lower() == "sift" else 32
            image_descriptors.append(np.zeros((1, dim), dtype=np.float32))
            
    if not all_descriptors:
        raise ValueError("No descriptors found in the dataset.")
        
    stacked_descriptors = np.vstack(all_descriptors)
    
    # Subsample descriptors if the pool is too large, saving K-Means compute time
    if len(stacked_descriptors) > 50000:
        idx = np.random.choice(len(stacked_descriptors), 50000, replace=False)
        stacked_descriptors = stacked_descriptors[idx]
        
    logger.info("Building KMeans codebook...")
    # Build the visual vocabulary using K-Means clustering on the raw descriptors
    kmeans = KMeans(n_clusters=codebook_size, random_state=42, n_init=10)
    kmeans.fit(stacked_descriptors)
    centers = kmeans.cluster_centers_
    
    logger.info("Aggregating into VLAD representations...")
    vlad_features = []
    for descs in image_descriptors:
        # Initialize an empty VLAD vector (K, D)
        vlad = np.zeros((codebook_size, centers.shape[1]), dtype=np.float32)
        
        if descs.sum() != 0: # Ensure this isn't the empty fallback descriptor
            # Assign each local descriptor to its nearest visual word (cluster center)
            labels = kmeans.predict(descs)
            
            for k in range(codebook_size):
                # Accumulate the residual differences between the descriptors and their cluster center
                if np.sum(labels == k) > 0:
                    vlad[k] = np.sum(descs[labels == k] - centers[k], axis=0)
                    
        # Flatten the (K, D) matrix into a single (K*D,) global representation vector
        vlad = vlad.flatten()
        
        # Apply Power Normalization (Sign square root) to dampen bursty visual features
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
        
        # Apply final L2 normalization
        norm = np.linalg.norm(vlad)
        if norm > 1e-6:
            vlad /= norm
            
        vlad_features.append(vlad)
        
    vlad_features = np.array(vlad_features)
    
    # Split into train/val for KNN (e.g., 80% train, 20% val) using a deterministic seed
    np.random.seed(42)
    indices = np.random.permutation(len(vlad_features))
    split = int(0.8 * len(vlad_features))
    train_idx, val_idx = indices[:split], indices[split:]
    
    X_train, X_val = vlad_features[train_idx], vlad_features[val_idx]
    
    results = {}
    for task in ['motion', 'depth', 'exposure']:
        # Extract corresponding task labels from the dataframe
        y = df[f'{task}_label'].values
        y_train, y_val = y[train_idx], y[val_idx]
        
        # Evaluate downstream task accuracy using Cosine KNN 
        # (Standard for normalized VLAD representations)
        knn = KNeighborsClassifier(n_neighbors=5, metric='cosine')
        knn.fit(X_train, y_train)
        acc = knn.score(X_val, y_val)
        
        results[task] = acc
        logger.info(f"✅ [VLAD {method.upper()}] {task} Acc: {acc:.4f}")
        
    return results

def run_augmentation_ablation(save_path: str) -> None:
    """
    Runs a rapid SimCLR pretraining sweep across 4 different augmentation variants
    to evaluate how contrastive transform strategies impact downstream KNN accuracy.
    
    This function systematically tests "minimal", "simclr_standard", "simclr_blur", 
    and "aggressive" augmentations, executing a full train->extract->probe cycle 
    for each variant.

    Args:
        save_path (str): CSV file path where the ablation metrics will be saved.
    """
    logger.info("🔄 [metrics] Starting Augmentation Ablation Study...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Define the four transform pipelines to compare
    variants = ["minimal", "simclr_standard", "simclr_blur", "aggressive"]
    
    results = []
    
    for variant in variants:
        logger.info(f"=== Ablation Variant: {variant} ===")
        
        # Re-initialize configuration with 3 epochs for rapid extra-credit prototyping
        config = SimCLRConfig(epochs=3) 
        
        # Dynamically inject the current augmentation variant into the DataConfig
        data_config = DataConfig(batch_size=config.batch_size, augmentation_variant=variant)
        
        unlabeled_loader, train_loader, val_loader = get_dataloaders(data_config)
        
        # Initialize a fresh ResNet-18 model and optimizer for each variant
        model = SimCLR(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        
        # ----- Pretraining Phase -----
        model.train()
        for epoch in range(config.epochs):
            for batch in unlabeled_loader:
                # Handle varying dataset tuple formats (images vs images+labels)
                if len(batch) == 2 and isinstance(batch, (list, tuple)):
                    x_i, x_j = batch
                else:
                    x_i, x_j = batch[0], batch[1]
                
                x_i, x_j = x_i.to(device), x_j.to(device)
                optimizer.zero_grad()
                
                # Pass both augmented views through the encoder and projection head
                z_i = model(x_i)
                z_j = model(x_j)
                
                # Calculate the Normalized Temperature-scaled Cross Entropy loss
                loss = nt_xent_loss(z_i, z_j, config.temperature)
                
                loss.backward()
                optimizer.step()
                
        # ----- Evaluation Phase -----
        # Extract features from the trained backbone (ignoring the projection head)
        train_features, train_labels = extract_features(model.backbone, train_loader, device)
        val_features, val_labels = extract_features(model.backbone, val_loader, device)
        
        for task in ['motion', 'depth', 'exposure']:
            # Probe the extracted features using Cosine KNN
            acc = knn_probe(train_features, train_labels[task], val_features, val_labels[task])
            results.append({
                "Variant": variant,
                "Task": task,
                "Accuracy": acc
            })
            logger.info(f"Variant: {variant} | Task: {task} | Acc: {acc:.4f}")
            
        # Clear CUDA memory between variant runs to prevent VRAM Out Of Memory errors
        torch.cuda.empty_cache()
        
    # Write the ablation results to a CSV file
    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    with open(save_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=["Variant", "Task", "Accuracy"])
        writer.writeheader()
        writer.writerows(results)
    logger.info(f"✅ [metrics] Saved ablation metrics to {save_path}")
