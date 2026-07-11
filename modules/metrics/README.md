# Metrics Module

> Performs quantitative evaluations (clustering, baselines, ablations).

---

## 1. What This Module Does
This module performs quantitative evaluation of the models trained in earlier phases. Specifically, it:
1. Calculates clustering metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz) on the frozen embeddings.
2. Extracts SIFT/ORB descriptors, aggregates them using VLAD (K=32), and computes KNN baseline accuracies for comparison.
3. Runs an ablation study on the data augmentation pipelines (Minimal, Standard, Standard+Blur, Aggressive) during SimCLR pretraining to evaluate their impact.

---

## 2. Setup & Execution
The primary entry point for execution is the extra credit notebook:
```bash
jupyter nbconvert --to script notebooks/05_extra_credit.ipynb
python notebooks/05_extra_credit.py
```
This notebook automatically extracts features, runs the metrics, evaluates baselines, and logs results.

---

## 3. Configuration Parameters
All configurations are stored in `MetricsConfig` in `modules/metrics/config.py`:
- `clustering_save_path`: `logs/clustering_metrics.csv`
- `ablation_save_path`: `logs/augmentation_ablation.csv`
- `vlad_codebook_size`: 32
- `random_seed`: 42

---

## 4. Example Outputs
- `logs/clustering_metrics.csv`
- `logs/augmentation_ablation.csv`

---

## 5. Developer Retrospective
- **Successes:** Successfully integrated classical SIFT/VLAD baselines to prove the superiority of deep contrastive features.
- **Challenges:** Correlating clustering density (Davies-Bouldin) with downstream linear probe accuracy revealed that tighter clusters (MoCo v2) do not always yield better downstream motion accuracy than slightly looser but more structurally continuous clusters (BYOL).
