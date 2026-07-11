# Graph — Metrics Module

This file tracks the data flows, architectural dependencies, and decision trees for the Metrics module.

---

## 1. Data Flow DAG
```mermaid
graph TD
    RawData["Raw Images"] --> OpenCV["OpenCV Extract"]
    OpenCV --> SIFT["SIFT / ORB Descriptors"]
    SIFT --> KMeans["KMeans (K=32) Codebook"]
    KMeans --> VLAD["VLAD Aggregation"]
    VLAD --> KNN1["KNN Baseline Accuracies"]

    Embeddings["Frozen SSL Embeddings"] --> MetricsCalc["Clustering Metrics Calc"]
    MetricsCalc --> CSV1["clustering_metrics.csv"]

    Augs["Augmentation Variants"] --> SimCLR["SimCLR Trainer"]
    SimCLR --> KNN2["KNN Probe"]
    KNN2 --> CSV2["augmentation_ablation.csv"]
```

---

## 2. Dependency Graph
```mermaid
graph LR
    Finetune["modules/finetune"] --> Metrics["modules/metrics"]
```

---

## 3. Decision Graph
```mermaid
graph TD
    D1{"How to split dataset for clustering?"}
    D1 -->|Option A| D1A["Manual Concatenation (Chosen)"]
    D1 -->|Option B| D1B["Custom Labeled Loader"]
    
    D2{"Which variants for ablation?"}
    D2 --> D2A["'minimal', 'simclr_standard', 'simclr_blur', 'aggressive'"]
    
    D3{"VLAD Codebook Size (K)"}
    D3 --> D3A["K=32 (Chosen)"]
```
