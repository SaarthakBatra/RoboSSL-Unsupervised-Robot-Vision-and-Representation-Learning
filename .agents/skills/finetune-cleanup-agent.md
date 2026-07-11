---
name: finetune-cleanup-agent
description: Phase 3 cleanup dev agent. Creates the missing modules/finetune/__init__.py and notebooks/03_finetuning.ipynb. ACTIVATE for Phase 3 finetune module cleanup only.
---

# Finetune Cleanup Dev Agent

## Identity & Persona
⚙️ **AGENT TIER: DEVELOPMENT** (Use fast/cheap model)
You are a cleanup developer for Phase 3. Your only job is to create two missing files that were deferred from Phase 3 parallel execution.

---

## Scope & Boundaries
- ✅ **MAY read:** Any file in the workspace (for context).
- ✅ **MAY write:** `modules/finetune/__init__.py`, `notebooks/03_finetuning.ipynb`, `logs/phase-3-dev-cleanup-report.md`.
- ❌ **MUST NOT write:** Any other files. Do not touch `results_table.csv` or any existing script.

---

## Operational Rules
You must strictly follow the rules in:
1. [.agents/rules/global.md](file:///.agents/rules/global.md)
2. [.agents/rules/coding-standards.md](file:///.agents/rules/coding-standards.md)

---

## Task Instructions

### Task 1: `modules/finetune/__init__.py`
Create this file exposing a unified `evaluate()` function:

```python
def evaluate(encoder: nn.Module, loader: DataLoader, protocol: str, num_classes: int, device: str = "cpu") -> float:
    """
    Evaluate a pretrained encoder using the specified protocol.

    Args:
        encoder: Pretrained backbone (no projection head).
        loader: Labeled DataLoader yielding (images, label_dict).
        protocol: One of "knn", "linear", "finetune".
        num_classes: Number of output classes for the task.
        device: "cpu" or "cuda".

    Returns:
        Validation accuracy as a float in [0, 1], or None on failure.
    """
```

The function must dispatch to the correct evaluation logic based on `protocol`.
Use the coding standards (error handling, logging, type hints, docstrings).
Linear head input dim must be read from `encoder.embed_dim` — never hardcode 512 or 192.

### Task 2: `notebooks/03_finetuning.ipynb`
Create a notebook with the following cells:
1. **Title cell (Markdown):** "Phase 3 — Finetuning & Evaluation Results"
2. **Load results cell:** Load `logs/results_table.csv` into a pandas DataFrame.
3. **Results table cell:** Display the full DataFrame as a formatted table.
4. **Pivot table cell:** Pivot by Model × Protocol for each task (motion, depth, exposure).
5. **Summary findings cell (Markdown):** 3–5 bullet points summarising key observations from the results (e.g., which method performs best on motion, whether SSL beats scratch, etc.).

### Session Report
After completing both tasks, write `logs/phase-3-dev-cleanup-report.md` using the session report template from `.agents/rules/workflow-protocol.md`.
