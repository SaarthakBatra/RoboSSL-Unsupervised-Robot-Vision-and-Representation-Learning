# Graph — Finetune Module

This file tracks the data flows, architectural dependencies, and decision trees for the Finetune module.

---

## 1. Data Flow DAG
```mermaid
graph TD
    SSL[SSL Embeddings] --> Finetune[Downstream Task Protocol]
    Finetune --> Linear[Linear Probe]
    Finetune --> Full[Full Finetune]
    Linear --> Metrics[Accuracy Metrics]
    Full --> Metrics
    Metrics --> ResultsCSV[results_table.csv]
```

---

## 2. Dependency Graph
```mermaid
graph LR
    SSL["modules/ssl"] --> Finetune["modules/finetune"]
    Finetune --> Visualization["modules/visualization"]
    Finetune --> Metrics["modules/metrics"]
```

---

## 3. Decision Graph
```mermaid
graph TD
    Decision{"Hyperparameter Tuning Strategy"}
    GridSearch["Grid Search"]
    Optuna["Bayesian Optimization (Optuna)"]
    Decision --> GridSearch
    Decision --> Optuna
    Optuna --> |"Chosen: High efficiency"| Implementation
```
