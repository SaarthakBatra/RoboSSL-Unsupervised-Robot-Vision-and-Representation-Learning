"""
Metrics Configuration Module

This module defines the configuration parameters for downstream evaluation and clustering metrics,
including clustering quality metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz),
VLAD classical baselines, and augmentation ablation studies.
"""
from dataclasses import dataclass

@dataclass
class MetricsConfig:
    """
    Configuration for downstream evaluation and clustering metrics.
    
    Attributes:
        clustering_save_path (str): File path to export the clustering quality CSV results.
        ablation_save_path (str): File path to export the augmentation ablation CSV results.
        vlad_codebook_size (int): Number of K-Means clusters (K) used to build the VLAD codebook.
        random_seed (int): Deterministic seed for reproducible K-Means clustering and train/val splitting.
    """
    clustering_save_path: str = "logs/clustering_metrics.csv"
    ablation_save_path: str = "logs/augmentation_ablation.csv"
    vlad_codebook_size: int = 32
    random_seed: int = 42
