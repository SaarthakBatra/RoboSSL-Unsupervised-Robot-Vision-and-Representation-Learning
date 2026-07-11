---
trigger: model_decision
description: Python/ML coding standards — type hints, docstrings, Jupyter rules, reproducibility, logging.
---

# Coding Standards — ERIC Robotics

> These standards apply to all Python code in this project.
> Relevant for dev agents implementing any module.

---

## LANGUAGE & ENVIRONMENT

- Python 3.10+ only
- All heavy training invoked via `!python scripts/train_<module>.py` from notebook cells
- Never run training loops inside a notebook kernel — use subprocess calls
- PyTorch for all ML code; `timm` for backbone models
- Package management: `pip` with `requirements.txt` at repo root

---

## TYPE HINTS (Mandatory on Every Function)

```python
from typing import Optional, List, Tuple, Dict
import torch
from torch.utils.data import DataLoader

def get_dataloaders(
    data_dir: str,
    batch_size: int = 128,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    ...
```

---

## DOCSTRINGS (Google Style, Mandatory)

Every function, class, and module must have a docstring:

```python
def get_backbone(name: str, pretrained: bool = False) -> torch.nn.Module:
    """Return a backbone encoder without a projection head.

    Args:
        name: Architecture name. One of 'resnet18', 'vit_tiny'.
        pretrained: If True, load ImageNet-pretrained weights.

    Returns:
        nn.Module where forward(x) -> Tensor[B, embed_dim].

    Raises:
        ValueError: If name is not a supported architecture.
    """
```

---

## LOGGING (No print() in Production Code)

```python
import logging
logger = logging.getLogger(__name__)

logger.info("🔄 [Module] fn: Starting...")     # progress
logger.info("✅ [Module] fn: Done.")            # success
logger.warning("⚠️ Recoverable condition")      # non-fatal
logger.error("❌ [Module] fn: Failed — %s", e, exc_info=True)
```

Configure once at notebook/script entry point:
```python
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
```

---

## CONFIG DATACLASSES (No Magic Numbers)

All hyperparameters must live in a Config dataclass — never inline:

```python
from dataclasses import dataclass

@dataclass
class SimCLRConfig:
    batch_size: int = 128
    learning_rate: float = 3e-4
    temperature: float = 0.07
    epochs: int = 100
    projection_dim: int = 128
    backbone: str = "resnet18"
```

---

## REPRODUCIBILITY (Mandatory at Every Entry Point)

```python
import torch, numpy as np, random

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
```

Call `set_seed(42)` at the top of every notebook and every training script.

---

## DEVICE HANDLING

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info("Using device: %s", device)
```

Never hardcode `"cuda"` or `"cpu"`. Always use this pattern.

---

## CODE QUALITY RULES

- **Max function length:** 40 lines. Split into helpers if longer.
- **Max line length:** 100 characters.
- **Imports:** stdlib → third-party → local, each group separated by a blank line.
- **No commented-out code** in committed files — use git history instead.
- **No bare `except:`** — always catch specific exceptions first, then broad `Exception`.
- **Constants** in `UPPER_SNAKE_CASE` at module top level.
- **Classes** in `PascalCase`; **functions and variables** in `snake_case`.

---

## JUPYTER NOTEBOOK RULES

- **First cell:** imports + `set_seed(42)` + `logging.basicConfig(...)`
- **Training cells:** invoke via `!python scripts/train_<module>.py --config <cfg>`
- **Before committing:** `Kernel → Restart & Clear Output`, then re-run top-to-bottom
- **Naming:** `00_backbone_demo.ipynb`, `01_data_exploration.ipynb`, etc.
- **Never use notebooks** for logic that must be imported by another module

---

## MODULE FILE LAYOUT

```
modules/<module>/
├── __init__.py      ← public API only — no internal imports exposed
├── config.py        ← Config dataclass(es)
├── <core>.py        ← main implementation
└── utils.py         ← shared helpers (optional)

tests/unit/<module>/
└── test_<module>.py ← pytest unit tests, one file per module
```
