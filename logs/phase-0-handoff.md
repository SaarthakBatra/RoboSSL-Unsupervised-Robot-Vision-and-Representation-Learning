## Phase 0 Handoff — Backbone Module — 2026-07-08

🧠 **Written by:** Phase 0 Orchestrator

### What Was Accomplished
- [x] Module backbone: complete ✅
- [x] All gate checks: passed ✅

### Current State of Specs
| Module | Status | Key Exports / Contracts |
|---|---|---|
| backbone | complete | `get_backbone(name: str, pretrained: bool = False) -> nn.Module` |

### Cross-Phase Implications
Phase 1 (Data), Phase 2 (SSL), and Phase 3 (Finetune) must import the backbone via `get_backbone`.
- The backbone exports the trunk ONLY (no projection heads).
- Supported arguments for `name`: `"resnet18"`, `"vit_tiny"`.
- The output embedding dimensions are fixed: ResNet-18 → `512`, ViT-Tiny → `192`. These can be read dynamically via `backbone.embed_dim`.
- Invalid backbones will return `None` per global error handling protocol, they will not raise a `ValueError`. 
- ViT-Tiny uses `vit_tiny_patch16_224` under the hood in `timm`.

### Unresolved Issues
None.

### Gate Check Results
| Check / Command | Result |
|---|---|
| `pytest tests/unit/backbone/ -v` | PASSED |
| `get_backbone('resnet18')(x).shape == (B, 512)` | PASSED |
| `get_backbone('vit_tiny')(x).shape == (B, 192)` | PASSED |
| `modules/backbone/spec.md` has no TBD fields | PASSED |

### Phase 1 Orchestrator Spawn Prompt
Provide the exact 3-line spawn prompt ready to copy-paste:

```
You are the Phase 1 Orchestrator Agent for the ERIC Robotics project.
Read `.agents/rules/global.md` first, then read `.agents/skills/phase-1-orchestrator.md` for your full instructions.
Do not write any code or make any decisions until you have read both files completely.
```
