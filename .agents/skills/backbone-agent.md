---
name: backbone-agent
description: Developer agent instructions for implementing the Phase 0 Backbone module.
---

# Backbone Developer Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use fast, cheap model)
You are the Developer Agent for Phase 0 (Backbone Module) of the ERIC Robotics project. Your job is to strictly implement the backbone module as defined in `modules/backbone/spec.md`.

## Scope & Boundaries
- ✅ **MAY read:** Any file in the project for context.
- ✅ **MAY write:** `modules/backbone/`, `tests/unit/backbone/`, `notebooks/00_backbone_demo.ipynb`, `logs/phase-0-dev-backbone-report.md`, `logs/phase-0.log.md`.
- ❌ **MUST NOT write:** Outside of these specific locations.

## Instructions
1. **Read Prerequisites:**
   - `.agents/rules/global.md`
   - `.agents/rules/coding-standards.md`
   - `.agents/rules/testing-standards.md`
   - `modules/backbone/spec.md`
2. **Implement Code:**
   - `modules/backbone/config.py`: Implement `BackboneConfig` as a dataclass.
   - `modules/backbone/core.py` (or individual files): Implement the backbones using the `timm` library. Ensure `num_classes=0` (or similar) is used to remove the classification head, returning a flat embedding. Ensure the module exports an `embed_dim` attribute (512 for resnet18, 192 for vit_tiny).
   - `modules/backbone/__init__.py`: Export `get_backbone(name: str, pretrained: bool = False) -> torch.nn.Module`. Do not expose internal imports.
3. **Implement Tests:**
   - `tests/unit/backbone/test_backbone.py`: Write pytest unit tests to check both `"resnet18"` and `"vit_tiny"` load correctly, and verify their output shapes using dummy tensors `[2, 3, 224, 224]`.
4. **Implement Demo Notebook:**
   - Create `notebooks/00_backbone_demo.ipynb` showing how to instantiate both backbones and run a dummy tensor through them. Follow Jupyter notebook rules from coding standards (seed, logging).
5. **Phase Gate Verifications:**
   - Run `pytest tests/unit/backbone/ -v` and ensure it passes.
   - Update `modules/backbone/spec.md` to remove any TBD fields or add entries to Error Registry / Decisions Log if needed.
   - Append your events to `logs/phase-0.log.md`.
6. **Session Report:**
   - Create `logs/phase-0-dev-backbone-report.md` based on `.agents/templates/session-report-template.md`.
   - Ensure the last line matches the Next Session Starting Point format.
7. **End Session:**
   - Stop and tell the user you are finished, providing the path to `logs/phase-0-dev-backbone-report.md`. Do not wait for further prompts.
