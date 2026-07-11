---
module_id: [name_of_module]
phase: [phase_number]
status: pending  # pending | in_progress | complete
depends_on: []
agent_tier: development
---

# Specification — [Module Name]

> **Owner:** [Role Name]
> **Status:** [PENDING | IN_PROGRESS | COMPLETE]
> **Description:** [A 1-2 sentence description of what this module does.]

---

## 1. Inputs

Document all inputs this module consumes (e.g. tensors, CSV rows, directories, configurations):
- **Input Name:** [Description of data, types, shape dimensions if Tensor, source].

---

## 2. Outputs

Document all outputs this module produces:
- **Output Name:** [Description of data, types, shape dimensions if Tensor, destination/save path].

---

## 3. Interface Contract

Define the exact python imports, function signatures, and properties exported by this module:

```python
# Exact import syntax
from modules.[module_id] import get_something

# Signature
def get_something(arg: Type) -> ReturnType:
    """
    [Google style docstring doc]
    """
    pass
```

---

## 4. Configuration

Define all hyperparameters, path constants, and settings as a typed dataclass:

```python
from dataclasses import dataclass

@dataclass
class ModuleConfig:
    parameter_name: Type = default_value  # description
```

---

## 5. Error Registry

*This section is updated progressively by developer agents as issues are encountered.*

| Error Code / Symptom | Root Cause | Resolution / Workaround |
|---|---|---|
| E-001 / [Symptom] | [Root cause detail] | [How to resolve or fallback safely] |

---

## 6. Decisions Log

*This section is append-only. Never delete or edit historical choices.*

### [YYYY-MM-DD] [Topic / Decision Title]
- **Options:** Option A | Option B | Option C
- **Chosen:** Option B
- **Reason:** [Why this choice was made in 1 sentence]
- **Impact:** [Downstream impacts on other modules or phases]

---

## 7. Usage Examples

Provide simple copy-pasteable snippets demonstrating how another module loads and uses this module's functions:

```python
# Example execution code
```
