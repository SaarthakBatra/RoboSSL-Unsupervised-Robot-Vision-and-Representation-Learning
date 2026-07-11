import logging
"""
Metrics Module

This module is responsible for:
1. `compute_clustering_metrics`: Evaluates embedding space purity (Silhouette, Davies-Bouldin, Calinski-Harabasz).
2. `evaluate_vlad_baseline`: Generates classical computer vision baselines (SIFT/ORB + VLAD).
3. `run_augmentation_ablation`: Systematically sweeps contrastive transforms to measure downstream impact.

All metrics are saved as CSV files in the `logs/` directory for final reporting.
"""

from typing import Dict, Any

from .config import MetricsConfig
from .core import compute_clustering_metrics, evaluate_vlad_baseline, run_augmentation_ablation

__all__ = [
    "compute_clustering_metrics",
    "evaluate_vlad_baseline",
    "run_augmentation_ablation",
    "MetricsConfig"
]
