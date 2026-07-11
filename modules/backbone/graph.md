# Graph — Backbone

This file tracks the data flows, architectural dependencies, and decision trees for the Backbone module.

---

## 1. Data Flow DAG

*Document the inputs, intermediate processing nodes, functions invoked, and final output data structures using Mermaid syntax.*

```mermaid
graph TD
    InputData["Input Image Tensor [B, 3, 224, 224]"]
    ProcessNode["get_backbone(name)"]
    OutputData["Embedding Tensor [B, embed_dim]"]

    InputData -->|Shape/Type| ProcessNode
    ProcessNode -->|Shape/Type| OutputData
```

---

## 2. Dependency Graph

*Document imports and dependencies mapping how this module interacts with downstream and upstream modules.*

```mermaid
graph LR
    ThisModule["modules.backbone (Read-Write)"]
    DownstreamData["modules.data (Read-Only)"]
    DownstreamSSL["modules.ssl (Read-Only)"]
    DownstreamFinetune["modules.finetune (Read-Only)"]

    ThisModule --> DownstreamData
    ThisModule --> DownstreamSSL
    ThisModule --> DownstreamFinetune
```

---

## 3. Decision Graph (Architecture Decision Records)

This section maps architectural trade-offs, options considered, and structural decisions made.

```mermaid
graph TD
    DecisionNode{"Decision: Model Library"}
    OptionA["Option A: torchvision.models"]
    OptionB["Option B: timm (Chosen)"]

    DecisionNode --> OptionA
    DecisionNode --> OptionB
```

### Decision History Log

#### [2026-07-07] Select timm for backbones
- **Options Considered:** torchvision.models, timm.
- **Chosen Alternative:** timm.
- **Justification:** Unified interface for both CNNs (ResNet) and Transformers (ViT) with easy access to feature extraction (num_classes=0).
- **Trade-off:** Adds an external dependency to requirements.txt.
