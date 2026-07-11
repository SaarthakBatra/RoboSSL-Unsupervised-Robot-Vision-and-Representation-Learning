# Graph — Visualization Module

This file tracks the data flows, architectural dependencies, and decision trees for the Visualization module.

---

## 1. Data Flow DAG
```mermaid
graph TD
    Data[modules.data] --> Notebook
    Backbone[modules.backbone] --> Notebook
    SSL[modules.ssl] --> Notebook
    Notebook --> |embeddings_dict, labels| VizCore[modules.visualization.core]
    VizCore --> |PCA/t-SNE| VizUtils[modules.visualization.utils]
    VizUtils --> |plots| Logs[logs/figures/*.png]
```

---

## 2. Dependency Graph
```mermaid
graph LR
    Finetune["modules/finetune"] --> Visualization["modules/visualization"]
```

---

## 3. Decision Graph
```mermaid
graph TD
    A[Notebook Loop] --> B{Label Type}
    B --> |Motion| C[Create Grid]
    B --> |Depth| C
    B --> |Exposure| C
```
