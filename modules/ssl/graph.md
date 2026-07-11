# Graph — SSL Module

This file tracks the data flows, architectural dependencies, and decision trees for the SSL module.

---

## 1. Data Flow DAG
```mermaid
graph TD
    DataLoader --> TrainSimCLR
    DataLoader --> TrainMoCoV2
    DataLoader --> TrainBYOL

    TrainSimCLR --> CheckpointSimCLR
    TrainMoCoV2 --> CheckpointMoCoV2
    TrainBYOL --> CheckpointBYOL

    CheckpointSimCLR --> SimCLREmbeddings
    CheckpointMoCoV2 --> MoCoEmbeddings
    CheckpointBYOL --> BYOLEmbeddings

    SimCLREmbeddings --> VizSimCLR[logs/figures/simclr_smoke_tsne.png]
    MoCoEmbeddings --> VizMoCo[logs/figures/mocov2_smoke_tsne.png]
    BYOLEmbeddings --> VizBYOL[logs/figures/byol_smoke_tsne.png]
```

---

## 2. Dependency Graph
```mermaid
graph LR
    Backbone["modules/backbone"] --> SSL["modules/ssl"]
    Data["modules/data"] --> SSL
    SSL --> Finetune["modules/finetune"]
    
    subgraph Parallel Implementation
        SSL_SimCLR["modules/ssl/simclr.py"]
        SSL_MoCo["modules/ssl/mocov2.py"]
        SSL_BYOL["modules/ssl/byol.py"]
    end
```

---

## 3. Decision Graph
- **Strict Isolation:** Enforced to allow parallel agent execution without filesystem conflicts.
- **Queue Size (MoCo v2):** Reduced to 512 due to the small dataset limit (500 frames).
- **Target Momentum (BYOL):** Standard 0.99 for EMA updates.
