# Backbone Module

> Provides the shared encoder trunk for all SSL methods and downstream fine-tuning.

---

## 1. What This Module Does

The backbone module provides a unified interface to load neural network encoder trunks without their classification or projection heads. It supports ResNet-18 (primary) and ViT-Tiny (ablation). The loaded models extract features from images to be used by self-supervised learning methods (SimCLR, MoCo v2, BYOL) and downstream tasks. By removing the projection heads, it ensures that all methods share exactly the same underlying feature extractor.

---

## 2. Setup & Execution

Provide exact commands to execute scripts or notebooks owned by this module:

```bash
# Open and run the demo notebook:
jupyter notebook notebooks/00_backbone_demo.ipynb
```

No special datasets are required to initialize the backbones, though images of shape (B, 3, 224, 224) are expected for forward passes.

---

## 3. Configuration Parameters

Explain the primary variables in the `Config` dataclass and their effects on execution:

| Parameter | Type | Default Value | Description |
|---|---|---|---|
| `name` | `str` | `"resnet18"` | The architecture name. Must be `"resnet18"` or `"vit_tiny"`. |
| `pretrained` | `bool` | `False` | Whether to load ImageNet pre-trained weights. |

---

## 4. Example Outputs

The `get_backbone` function returns a `torch.nn.Module`.
When a tensor of shape `[B, 3, 224, 224]` is passed through:
- ResNet-18 output shape: `[B, 512]`
- ViT-Tiny output shape: `[B, 192]`

Both models expose an `embed_dim` attribute containing the output dimension.

---

## 5. Developer Retrospective

*This section is filled by developer agents at the end of their implementation passes.*

- **What went well:** [TBD]
- **Key challenges faced:** [TBD]
- **Solutions & Workarounds:** [TBD]
- **Lessons for the future:** [TBD]
