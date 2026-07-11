# ERIC Robotics — Master Implementation Plan
### Unsupervised Representation Learning + Core Vision Checks

> **Document Owner:** Planning Conversation (this chat)
> **Status:** APPROVED v2.0
> **Last Updated:** 2026-07-07

---

## 1. Project Goal

Build a top-class submission for ERIC Robotics' selection test on **Unsupervised (Self-Supervised) Representation Learning**. The project will:

- Pretrain visual representations on ≤500 unlabeled frames from TUM RGB-D (`fr1/desk`)
- Implement **three SSL methods**: SimCLR, MoCo v2, BYOL — compared side by side
- Fine-tune with **three evaluation protocols**: KNN probe, linear probe, full fine-tune
- Compare against a from-scratch baseline
- Visualise embeddings with **t-SNE and PCA** — *visualization matters as much as accuracy*
- Complete **all four extra credit items**
- Use **ResNet-18** as primary backbone + **ViT-Tiny** as a secondary ablation
- Deliver in **Jupyter notebooks** committed to GitHub

> **README mandate:** "Visualization is as important as raw accuracy here." This shapes the entire phase strategy — visualization starts in Phase 1, not Phase 4.

---

## 2. Agent Hierarchy & Workflow

### 2.1 Conversation Roles

```
┌─────────────────────────────────────────────────────────┐
│    PLANNING CONVERSATION (this chat)                    │
│    Role: Creates ALL .agents/ files, templates,         │
│    module skeletons, logs structure, docker files,      │
│    and this implementation plan.                        │
│    Final output: Global Orchestrator spawn prompt.      │
│    This conversation's role ENDS after file creation.   │
└───────────────────────┬─────────────────────────────────┘
                        │ Hands off via spawn prompt
                        ▼
┌─────────────────────────────────────────────────────────┐
│    GLOBAL ORCHESTRATOR (new chat)                       │
│    🧠 TIER: ORCHESTRATION (use most capable model)      │
│    Role: Permanent hub. You ALWAYS return here          │
│    between phases. Coordinates all phase orchestrators. │
│    Reads implementation_plan.md + all phase logs.       │
│    Validates phase gates. Generates phase orch prompts. │
└──┬────────────────────────────────────────────────────┬─┘
   │                                                    │
   ▼                                                    ▼
Phase N Orchestrator                         Phase N+1 Orchestrator
(new chat, 🧠 ORCHESTRATION)                (new chat, 🧠 ORCHESTRATION)
Fills module spec.md                         Fills next module spec.md
Writes .agents/skills/<module>-agent.md      etc.
Gives 3-line spawn prompt
   │
   ▼
Dev Agent (new chat, ⚙️ DEVELOPMENT tier — use fast/cheap model)
Reads spec.md + all rules
Implements module
Writes session report to logs/
```

### 2.2 Golden Rules (Hardcoded in `.agents/rules/`)

**Rule A — Hub-and-Spoke (Never Chain):**
- You ALWAYS return to the Global Orchestrator between every phase
- Phase orchestrators are scoped specialists; Global Orchestrator holds the full picture
- Never spawn Phase N+1 Orchestrator from Phase N Orchestrator — always go via the hub

**Rule B — Filesystem as Message Bus:**
- Nothing important lives only in chat
- Every decision, instruction, output → written to a file before session ends
- Inter-agent communication = files in repo, not copy-pasted chat messages

**Rule C — Minimal Spawn Prompts:**
- Phase orchestrators write full dev agent instructions to `.agents/skills/<module>-agent.md` FIRST
- Spawn prompt you paste into new chat is always exactly 3 lines:
  ```
  You are the [Module] Development Agent for the ERIC Robotics project.
  Read `.agents/rules/global.md` first, then read `.agents/skills/<module>-agent.md` for your full instructions.
  Do not write any code until you have read both files completely.
  ```

**Rule D — Phase Gate Before Advancing:**
- Phase orchestrator produces a Phase Gate Checklist before any phase is declared complete
- You manually verify all gate checks
- Only after confirming "gate passed" to Global Orchestrator does the next phase begin

**Rule E — Session Report (Mandatory on Every Session End):**
- Every dev agent session ends by writing a report to `logs/phase-N-dev-<module>-report.md`
- Format defined in `.agents/templates/session-report-template.md`
- Last line of every report: "Next Session Starting Point: [exact 2-sentence orientation]"
- You relay only the file path to the orchestrator — it reads the file directly

**Rule F — Token Limit Monitoring:**
- After every 10 conversation turns: agent includes a brief context status in response header
- If 5+ large files read AND 3+ substantial code sections written: agent flags "⚠️ CONTEXT RISK"
- Before any turn that might hit limits: agent proactively writes session report and handoff
- NEVER let context compact mid-implementation — end session early with clean handoff
- Rule of thumb: 20 turns = plan a handoff; 25 turns = mandatory handoff

**Rule G — 95% Confidence Threshold:**
- Every agent (orchestrator or dev) must be at ≥95% confidence before any output
- If below 95%: ask targeted follow-up questions, wait for answers
- Never guess, never assume — ambiguity is a STOP condition

**Rule H — Agent Tier Labels:**
- Every skill file and spawn prompt is labelled:
  - `🧠 AGENT TIER: ORCHESTRATION` — use most capable model available
  - `⚙️ AGENT TIER: DEVELOPMENT` — use fast, cheap model

---

## 3. Repository Structure

```
ERIC Robotics/
│
├── .agents/                            ← Agent scaffolding (gitignored before final push)
│   ├── rules/
│   │   ├── global.md                   ← FIRST file every agent reads
│   │   ├── workflow-protocol.md        ← Hybrid spec + phase-wise log format
│   │   ├── coding-standards.md         ← Python/Jupyter/ML code rules
│   │   ├── architecture.md             ← Module DAG + import contracts
│   │   └── testing-standards.md        ← Gate conditions per phase
│   │
│   ├── skills/
│   │   ├── global-orchestrator.md      ← Global Orchestrator spawn prompt
│   │   ├── phase-0-orchestrator.md     ← Phase 0 Orch skeleton
│   │   ├── phase-1-orchestrator.md     ← Phase 1 Orch skeleton
│   │   ├── phase-2-orchestrator.md     ← Phase 2 Orch skeleton
│   │   ├── phase-3-orchestrator.md     ← Phase 3 Orch skeleton
│   │   ├── phase-4-orchestrator.md     ← Phase 4 Orch skeleton
│   │   ├── backbone-agent.md           ← Filled by Phase 0 Orch before spawning
│   │   ├── data-agent.md               ← Filled by Phase 1 Orch before spawning
│   │   ├── ssl-agent.md                ← Filled by Phase 2 Orch before spawning
│   │   ├── finetune-agent.md           ← Filled by Phase 3 Orch before spawning
│   │   ├── visualization-agent.md      ← Filled by Phase 4 Orch before spawning
│   │   └── metrics-agent.md            ← Filled by Phase 4 Orch before spawning
│   │
│   └── templates/
│       ├── spec-template.md
│       ├── graph-template.md
│       ├── readme-template.md
│       ├── session-report-template.md
│       ├── handoff-template.md
│       └── phase-gate-template.md
│
├── modules/
│   ├── backbone/    ← Phase 0: spec.md / graph.md / README.md
│   ├── data/        ← Phase 1: spec.md / graph.md / README.md
│   ├── ssl/         ← Phase 2: spec.md / graph.md / README.md
│   ├── finetune/    ← Phase 3: spec.md / graph.md / README.md
│   ├── visualization/ ← Phase 4a: spec.md / graph.md / README.md
│   └── metrics/     ← Phase 4b: spec.md / graph.md / README.md
│
├── scripts/
│   ├── viz_utils.py               ← Shared t-SNE/PCA utility (built in Phase 1)
│   ├── download_checkpoints.sh    ← Downloads checkpoints from hosted storage
│   └── train_<method>.py          ← Per-method training scripts (built in Phase 2)
│
├── logs/
│   ├── phase-0.log.md             ← Append-only event log (gitignored)
│   ├── phase-1.log.md             ← (gitignored)
│   ├── phase-2.log.md             ← (gitignored)
│   ├── phase-3.log.md             ← (gitignored)
│   ├── phase-4.log.md             ← (gitignored)
│   └── figures/                   ← All plot PNGs (committed to repo ✅)
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│       └── smoke_test.py          ← 50-frame full pipeline validator
│
├── notebooks/                     ← Final Jupyter deliverables (committed ✅)
│   ├── 00_backbone_demo.ipynb
│   ├── 01_data_exploration.ipynb
│   ├── 01b_label_review.ipynb
│   ├── 01c_embedding_sanity.ipynb ← Untrained backbone viz (built in Phase 1)
│   ├── 02_ssl_pretraining.ipynb   ← SSL training + per-method smoke viz
│   ├── 03_finetuning.ipynb
│   ├── 04_visualization.ipynb     ← Polish pass (perplexity sweep, comparison grid)
│   └── 05_extra_credit.ipynb
│
├── data/                          ← (gitignored)
├── checkpoints/                   ← (gitignored — see download_checkpoints.sh)
│
├── docker/
│   ├── Dockerfile.cpu
│   ├── Dockerfile.gpu
│   └── test_docker.sh
│
├── .gitignore                     ← See Section 8 for required entries
├── requirements.txt
├── implementation_plan.md
├── CHANGELOG.md
└── README.md
```

---

## 4. Phase-by-Phase Breakdown

---

### PHASE 0 — Backbone Module
**Owner:** Phase 0 Orchestrator + Backbone Dev Agent
**Purpose:** Define the shared interface that ALL other modules depend on. Must be completed and gate-passed before any other phase begins.

#### Scope
- Implement `get_backbone(name: str, pretrained: bool = False) -> nn.Module`
- Supported names: `"resnet18"`, `"vit_tiny"`
- Backbone exports: encoder trunk only (NO projection heads — each SSL module owns its own)
- Library: `timm` for both backbones
- Output embedding dimensions: ResNet-18 → 512d, ViT-Tiny → 192d, read via `backbone.embed_dim`

#### Outputs
- `modules/backbone/__init__.py` — exports `get_backbone()`
- `modules/backbone/resnet.py`, `vit.py`, `config.py`
- `tests/unit/backbone/`
- `notebooks/00_backbone_demo.ipynb`

#### Phase Gate Checks
- `pytest tests/unit/backbone/ -v` → all green
- `get_backbone('resnet18')(x).shape == (B, 512)` ✅
- `get_backbone('vit_tiny')(x).shape == (B, 192)` ✅
- `modules/backbone/spec.md` has no TBD fields

---

### PHASE 1 — Data Module
**Owner:** Phase 1 Orchestrator + Data Dev Agent
**Depends on:** Phase 0

#### Scope
- Download TUM RGB-D `fr1/desk` sequence
- Extract RGB frames, apply uniform temporal stride → ≤500 unlabeled frames
- Build augmentation pipeline (SimCLR-standard + 3 ablation variants)
- Auto-label frames for three distinct tasks:
  - **Motion/Blur (5 classes):** Laplacian blur score + translation pose velocity.
  - **Depth Proximity (3 classes):** Average depth in center 100x100 pixels (Class 0: Close <0.8m, Class 1: Mid 0.8-1.5m, Class 2: Far >1.5m).
  - **Exposure (3 classes):** Average RGB brightness (Class 0: Under-exposed <80, Class 1: Balanced 80-180, Class 2: Over-exposed >180).
- Final labeled set: `data/processed/reviewed_labels.csv` — **hard cap: ≤500 total rows**, containing columns: `[frame_path, motion_label, depth_label, exposure_label, is_reviewed]`.
- Build `DataLoader` objects: unlabeled (pretraining), labeled train/val/test (70/15/15 splits) yielding `(x, y_dict)` where `y_dict = {"motion": y_motion, "depth": y_depth, "exposure": y_exposure}`.
- **Build `scripts/viz_utils.py`** — shared `plot_embeddings(embeddings, labels, method)` utility used by Phase 1 sanity check and Phase 2 smoke visualizations.
- **Run embedding sanity check**: embed all frames with *untrained* ResNet-18 → t-SNE/PCA via `viz_utils.py` → save to `logs/figures/` (colored by motion, depth, and exposure respectively) → confirms the full visualization pipeline works end-to-end before any training begins.

#### Labeling Strategy
**Step 1 — Auto-label:** Extract metrics (Laplacian, translation velocity, center depth mean, RGB brightness mean) → quantile-bucket or threshold into classes.
**Step 2 — Manual Review:** Jupyter widget, 3×3 grid, keyboard shortcuts 0-4/Enter/S(skip) (reviews and updates `motion_label`).
**Step 3 — Final set:** reviewed → use `manual_label` for motion; unreviewed/untouched → use `auto_label`.

#### Augmentation Variants
| Variant | Transforms |
|---|---|
| Minimal | Crop + flip |
| SimCLR Standard | + color jitter + grayscale |
| SimCLR + Blur | + Gaussian blur (default) |
| Aggressive | + solarization + rotation |

#### Outputs
- `modules/data/dataset.py`, `transforms.py`, `labeling.py`, `dataloader.py`
- `data/processed/reviewed_labels.csv`
- `scripts/viz_utils.py` — shared t-SNE/PCA/scatter utility
- `notebooks/01_data_exploration.ipynb`, `01b_label_review.ipynb`
- `notebooks/01c_embedding_sanity.ipynb` — untrained backbone viz (pipeline smoke test)
- `logs/figures/embedding_sanity_motion.png`, `embedding_sanity_depth.png`, `embedding_sanity_exposure.png`

#### Phase Gate Checks
- `pytest tests/unit/data/ -v` → all green
- DataLoader tensor shape: `(B, 3, 224, 224)` single-view, `(B, 2, 3, 224, 224)` SSL pair. Target labels dict contains `motion`, `depth`, `exposure` keys of shape `[B]`.
- **`assert len(pd.read_csv('data/processed/reviewed_labels.csv')) <= 500`** — hard cap ✅
- `reviewed_labels.csv` has ≥400 reviewed frames (floor) and ≤500 total rows (ceiling).
- `logs/figures/embedding_sanity_motion.png` exists and is non-empty.
- All 4 augmentation variants produce visually correct outputs.
- E2E smoke test passes with 50 frames.

---

### PHASE 2 — SSL Module (Strictly Parallel & Isolated)
**Owner:** Phase 2 Orchestrator + 3 SSL Dev Agents
**Depends on:** Phase 0 + Phase 1

**Design principle:** The 3 SSL methods (SimCLR, MoCo v2, BYOL) will be developed strictly in parallel by 3 separate agents running simultaneously. To avoid filesystem race conditions, NO files will be shared during development. Each method gets its own train script, its own results CSV, and its own module file. 

#### File Isolation Strategy
- **SimCLR:** `scripts/train_simclr.py`, `logs/results_table_simclr.csv`, `modules/ssl/simclr.py`
- **MoCo v2:** `scripts/train_mocov2.py`, `logs/results_table_mocov2.csv`, `modules/ssl/mocov2.py`
- **BYOL:** `scripts/train_byol.py`, `logs/results_table_byol.csv`, `modules/ssl/byol.py`

#### Asynchronous Partial Gates
Instead of waiting for all 3 to finish, Phase 2 is split into 3 partial gates (Gate 2a, Gate 2b, Gate 2c). As soon as the FIRST method passes its partial gate, Phase 3 (Finetuning) will be initialized, pipelining the work.

#### Phase 2 Merge Gate
Once all 3 methods are complete, the Phase 2 Orchestrator performs a merge:
1. Concatenate the 3 partial CSVs into `logs/results_table.csv`
2. Create `modules/ssl/__init__.py` exposing the unified `get_encoder()` interface

#### Outputs (Per Method)
- `checkpoints/<method>_resnet18_epoch_N.pt`
- `logs/ssl_training_<method>.json`
- `logs/figures/<method>_smoke_tsne.png`
- `logs/results_table_<method>.csv`

#### Phase Gate Checks (Per Method: 2a, 2b, 2c)
- Method trains for 10 epochs without NaN loss
- Loss decreasing over 10 epochs
- Checkpoint saves correctly
- Smoke viz PNG exists
- KNN accuracy in method-specific CSV is > random baseline (20%)
- Method-specific unit tests pass

#### Method Parameters
| Method | Projection Head | Loss | Key Risk |
|---|---|---|---|
| SimCLR | Linear(512,2048)→ReLU→Linear(2048,128) | NT-Xent τ=0.07 | Needs large batch for negatives |
| MoCo v2 | Linear(512,128)→ReLU→Linear(128,128) | InfoNCE, queue=4096 | Queue stale if LR too high |
| BYOL | Linear(512,4096)→BN→ReLU→Linear(4096,256) + predictor | MSE on normalized | Collapse if EMA momentum wrong |

#### Isolated Infrastructure
- **Strict Isolation (Option A):** There is NO shared `trainer.py` or `losses.py`. Each agent writes its own training loop and loss function entirely within its isolated module script (`modules/ssl/simclr.py`, `modules/ssl/mocov2.py`, `modules/ssl/byol.py`) and executed via its isolated training script (`scripts/train_<method>.py`).
- `modules/ssl/__init__.py` — (Read-only during development) Created only at the Merge Gate to export `get_encoder(method, checkpoint_path) -> nn.Module`.

#### Outputs
- `checkpoints/{simclr,mocov2,byol}_resnet18_epoch_N.pt` (backbone weights only).
- `logs/ssl_training_{simclr,mocov2,byol}.json` — loss curves.
- `logs/figures/{simclr,mocov2,byol}_smoke_tsne.png` — smoke visualizations.
- `logs/results_table.csv` — KNN accuracies populated progressively.
- `notebooks/02_ssl_pretraining.ipynb` — training + per-method smoke viz cells.

#### Phase Gate Checks
- All 3 methods train for 10 epochs without NaN loss.
- Loss decreasing over 10 epochs for all methods.
- Checkpoints save and reload correctly (`get_encoder()` loads without error).
- `logs/figures/` contains 3 smoke viz PNGs.
- KNN accuracies for all 3 methods/tasks are in `results_table.csv` and > random baseline.
- `pytest tests/unit/ssl/ -v` → all green.

---

### PHASE 3 — Fine-tuning Module (Strictly Parallel & Isolated)
**Owner:** Phase 3 Orchestrator + 4 Evaluation Dev Agents
**Depends on:** Phase 0 + Phase 1 + Phase 2

> **Note:** KNN results already exist in `logs/results_table.csv` from Phase 2. Phase 3 runs 4 agents simultaneously — one per model — each completing linear probe + full fine-tune for all 3 tasks. A 4th agent handles the from-scratch supervised baseline.

#### File Isolation Strategy
Each agent writes to strictly isolated files. No shared Python files are written during parallel execution.

| Agent | Checkpoint Input | Isolated Script | Isolated Results |
|---|---|---|---|
| SimCLR Evaluator | `checkpoints/simclr_resnet18_epoch_100.pt` | `scripts/evaluate_simclr.py` | `logs/results_table_finetune_simclr.csv` |
| MoCo v2 Evaluator | `checkpoints/mocov2_resnet18_epoch_100.pt` | `scripts/evaluate_mocov2.py` | `logs/results_table_finetune_mocov2.csv` |
| BYOL Evaluator | `checkpoints/byol_resnet18_epoch_200.pt` | `scripts/evaluate_byol.py` | `logs/results_table_finetune_byol.csv` |
| Scratch Baseline | None (random init) | `scripts/train_scratch.py` | `logs/results_table_finetune_scratch.csv` |

#### Evaluation Protocols (Per Agent)
Each SSL agent runs two protocols on its frozen/unfrozen encoder:
- **Linear Probe:** Freeze backbone, train single `Linear(512, num_classes)` head per task.
- **Full Fine-tune:** Backpropagate through all layers at LR × 0.1.

The Scratch agent runs:
- **Linear Probe:** Frozen random-init backbone + linear head.
- **Full Fine-tune:** Full supervised training from random init.

#### Phase 3 Merge Gate
Once all 4 agents pass their partial gates:
1. Concatenate the 4 partial CSVs + existing KNN rows from Phase 2 into final `logs/results_table.csv`.
2. `modules/finetune/__init__.py` created exposing `evaluate(encoder, loader, protocol) -> float`.
3. `notebooks/03_finetuning.ipynb` assembled showing the complete results matrix.

#### Evaluation Matrix (results_table.csv — Final State)
The results table tracks: `[Model, Task, Protocol, Accuracy]`
- Models: `Scratch`, `SimCLR`, `MoCoV2`, `BYOL`
- Protocols: `knn` (Phase 2), `linear` (Phase 3), `finetune` (Phase 3)
- Tasks: `motion`, `depth`, `exposure`
- **Total rows: 33** (4 models × 3 protocols × 3 tasks, minus 3 Scratch KNN rows which do not exist)

#### Phase Gate Checks (Per Agent: 3a SimCLR, 3b MoCo, 3c BYOL, 3d Scratch)
- Isolated script runs without error for both linear and fine-tune protocols.
- Method-specific results CSV populated with 6 rows (2 protocols × 3 tasks).
- Accuracies are non-zero and finite.

#### Phase 3 Merge Gate Checks
- `results_table.csv` contains all 33 rows fully populated.
- All SSL linear and fine-tune accuracies > scratch equivalents (SSL must beat random init).
- Full fine-tune accuracy > linear probe accuracy for all SSL methods (general trend).
- `pytest tests/unit/finetune/ -v` → all green.

---

### PHASE 3a — Hyperparameter Finetuning (Optuna Search)
**Owner:** Phase 3a Orchestrator + 4 Phase 3 Dev Agents
**Depends on:** Phase 3 (agents and scripts exist)

> **Purpose:** Systematically tune evaluation hyperparameters (linear probe and finetune) for all 3 ResNet-18 SSL methods and the Scratch baseline using Bayesian Optimization (Optuna).

#### File Modification Strategy
The existing Phase 3 evaluation scripts (`scripts/evaluate_<method>.py` and `scripts/train_scratch.py`) will be modified to include an Optuna study.

- **Optimization Scope:** Per-task optimization (independent studies for motion, depth, exposure).
- **Trials:** 20 trials per task per protocol (linear, finetune).
- **Pruning:** Optuna `MedianPruner` enabled for early stopping of unpromising trials (especially useful for full finetuning).
- **Search Space:**
  - `head_lr`: log-uniform `[1e-4, 1e-1]`
  - `backbone_lr` (finetune only): log-uniform `[1e-5, 1e-3]`
  - `weight_decay`: log-uniform `[1e-6, 1e-2]`
  - `epochs`: categorical `[10, 30, 50]`

#### Phase 3a Partial Gates (3a-i SimCLR, 3a-ii MoCo, 3a-iii BYOL, 3a-iv Scratch)
- Script successfully executes all 20 Optuna trials per task/protocol without crashing.
- Best accuracies are recorded and overwrite `logs/results_table_finetune_<method>.csv`.
- Optuna best parameters are saved to a file (e.g., `logs/optuna_best_params_<method>.json`).

#### Phase 3a Merge Gate
- All 4 updated finetune CSVs exist.
- `logs/results_table.csv` is updated with the new tuned accuracies.
- Finetune accuracies across the board are ≥ the initial Phase 3 results.

### PHASE 2b — ViT-Tiny SSL Ablation (Strictly Parallel & Isolated)
**Owner:** Phase 2b Orchestrator + 3 ViT-Tiny SSL Dev Agents
**Depends on:** Phase 0 + Phase 1 (runs concurrently alongside Phase 3 cleanup)

> **Purpose:** Train all 3 SSL methods (SimCLR, MoCo v2, BYOL) using the ViT-Tiny backbone as an ablation study. Produces a complete 2×3 backbone comparison grid (ResNet-18 vs ViT-Tiny) for Phase 4 visualization.

#### File Isolation Strategy

| Agent | Backbone | Checkpoint | Isolated Results |
|---|---|---|---|
| SimCLR ViT | ViT-Tiny (192d) | `checkpoints/simclr_vit_tiny_epoch_100.pt` | `logs/results_table_vit_simclr.csv` |
| MoCo v2 ViT | ViT-Tiny (192d) | `checkpoints/mocov2_vit_tiny_epoch_100.pt` | `logs/results_table_vit_mocov2.csv` |
| BYOL ViT | ViT-Tiny (192d) | `checkpoints/byol_vit_tiny_epoch_200.pt` | `logs/results_table_vit_byol.csv` |

#### Key Architecture Difference from Phase 2
- Backbone output dim: **192** (ViT-Tiny) vs 512 (ResNet-18)
- All projection heads must use `embed_dim = backbone.embed_dim` (read from model — never hardcode)
- All other hyperparameters (BS, τ, queue size, momentum, optimizer, epochs) are **identical** to Phase 2 decisions
- Isolated scripts: `scripts/train_simclr_vit.py`, `scripts/train_mocov2_vit.py`, `scripts/train_byol_vit.py`

#### Outputs (Per Method)
- `checkpoints/<method>_vit_tiny_epoch_N.pt` (backbone weights only)
- `logs/ssl_training_<method>_vit.json`
- `logs/figures/<method>_vit_smoke_tsne.png`
- `logs/results_table_vit_<method>.csv` (KNN only at this stage)

#### Phase 2b Partial Gates (2b-i SimCLR, 2b-ii MoCo, 2b-iii BYOL)
- Method trains without NaN loss
- ViT-Tiny checkpoint saved and loads correctly via `get_encoder()`
- Smoke viz PNG exists
- KNN accuracy is non-zero and finite (may be lower than ResNet-18 — this is a valid finding)

#### Phase 2b Merge Gate
- All 3 ViT-Tiny KNN CSVs exist
- `modules/ssl/__init__.py` can load ViT-Tiny checkpoints via `get_encoder(method, checkpoint_path)`

---

### PHASE 3b — ViT-Tiny Finetuning Ablation (Optuna Search)
**Owner:** Phase 3b Orchestrator + 4 ViT-Tiny Finetune Dev Agents
**Depends on:** Phase 2b (ViT-Tiny checkpoints must exist)

> **Purpose:** Evaluate all 3 ViT-Tiny SSL checkpoints PLUS a Scratch ViT-Tiny baseline via Linear Probing and Full Finetuning. Uses Optuna to aggressively regularize the ViT to prevent overfitting on the 500-frame dataset.

#### File Isolation Strategy

| Agent | Checkpoint Input | Isolated Script | Isolated Results |
|---|---|---|---|
| SimCLR ViT | `checkpoints/simclr_vit_tiny_epoch_100.pt` | `scripts/evaluate_simclr_vit.py` | `logs/results_table_finetune_vit_simclr.csv` |
| MoCo v2 ViT | `checkpoints/mocov2_vit_tiny_epoch_100.pt` | `scripts/evaluate_mocov2_vit.py` | `logs/results_table_finetune_vit_mocov2.csv` |
| BYOL ViT | `checkpoints/byol_vit_tiny_epoch_200.pt` | `scripts/evaluate_byol_vit.py` | `logs/results_table_finetune_vit_byol.csv` |
| Scratch ViT | None (Random init) | `scripts/train_scratch_vit.py` | `logs/results_table_finetune_vit_scratch.csv` |

#### Advanced ViT Regularization & Optuna Integration
Just like Phase 3a, we will run 20 Optuna trials per task/protocol. However, the search space is aggressively shifted for ViTs:
- `head_lr`: log-uniform `[1e-4, 1e-1]`
- `backbone_lr`: log-uniform `[1e-6, 5e-4]` (strict cap)
- `weight_decay`: log-uniform `[1e-4, 1e-1]` (heavy)
- `dropout`: uniform `[0.2, 0.6]` (injected before linear head)
- `label_smoothing`: uniform `[0.0, 0.2]`
- `llrd_decay` (Layer-wise LR Decay): uniform `[0.6, 0.9]`
- `epochs`: categorical `[10, 30, 50]`
- Pruning: `MedianPruner(n_warmup_steps=5)`

#### Strict Execution Order & Logging Mandate
Evaluation scripts must loop protocols and tasks exactly in this order:
1. Linear Probe (Motion -> Depth -> Exposure)
2. Full Finetune (Motion -> Depth -> Exposure)

Logging must follow this exact console output template:
```
[YYYY-MM-DD HH:MM:SS] INFO: === Starting Evaluation Phase: <PROTOCOL> ===
[YYYY-MM-DD HH:MM:SS] INFO: --- Task: <TASK> ---
[YYYY-MM-DD HH:MM:SS] INFO: [Trial <TRIAL_NUM>/20] Testing params: {...}
[YYYY-MM-DD HH:MM:SS] INFO: [Trial <TRIAL_NUM>] Epoch 01/10 | Train Loss: 1.24 | Val Acc: 45.2%
[YYYY-MM-DD HH:MM:SS] INFO: --- Best <TASK> <PROTOCOL> Accuracy: <BEST_ACC>% ---
```

#### Phase 3b Partial Gates (per method)
- Isolated script runs without error for both protocols, all 20 trials.
- Results CSV populated with 6 rows (2 protocols × 3 tasks).
- Best Optuna parameters dumped to `logs/optuna_best_params_vit_<method>.json`.

#### Phase 3b Merge Gate
- All 4 ViT-Tiny finetune CSVs exist.
- Results appended to `logs/results_table.csv` (adding 24 new rows: 4 methods × 2 protocols × 3 tasks).
- Total rows in `logs/results_table.csv` should be 57.

---

### PHASE 4 — Polish Visualization + Extra Credit
**Owner:** Phase 4 Orchestrator + Visualization Dev Agent + Metrics Dev Agent
**Depends on:** Phase 3 + Phase 2b + Phase 3b

> **This phase is a polish pass, not a build-from-zero pass.** Smoke visualizations already exist from Phase 2. `scripts/viz_utils.py` already exists from Phase 1. Phase 4 adds: perplexity sweep, final comparison grids, clustering metrics, SIFT/ORB, augmentation ablation.

#### Phase 4a — Polished Visualization (`notebooks/04_visualization.ipynb`)

**Data Extraction:**
- Embeddings must be extracted using the **full ~500 frame dataset** (not just validation) to ensure dense topology for t-SNE. This is achieved by combining `train` and `val` splits or passing the entire dataset into a new loader.

**Visualization Deliverables (The 3-Grid Strategy):**
For every grid described below, generate three versions colored by each task label (Motion, Depth, Exposure), yielding 9 grids total.

1. `resnet18_comparison_grid_color_<task>.png` (4x2):
   - Columns: Scratch | SimCLR | MoCo v2 | BYOL (ResNet-18)
   - Rows: PCA | t-SNE
2. `vit_tiny_comparison_grid_color_<task>.png` (4x2):
   - Columns: Scratch | SimCLR | MoCo v2 | BYOL (ViT-Tiny)
   - Rows: PCA | t-SNE
3. `backbone_ablation_summary_color_<task>.png` (2x2):
   - Columns: ResNet-18 | ViT-Tiny (Best Model: BYOL)
   - Rows: PCA | t-SNE

**t-SNE with perplexity sweep (5, 30, 50):** Show all 3 perplexities, explain which reveals what. All plots must use fixed random seeds, labeled axes, and consistent color schemes.

#### Phase 4b — Extra Credit (`notebooks/05_extra_credit.ipynb`)

**Clustering Metrics:** Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz — for all 4 methods, frozen embeddings.

**Classical Descriptors vs CNN:** SIFT → VLAD-aggregated → accuracy. ORB → VLAD → accuracy. Compare against SimCLR/BYOL frozen.

**Augmentation Ablation:** Train SimCLR with each of 4 augmentation variants → plot augmentation complexity vs KNN accuracy.

#### Outputs
- `notebooks/04_visualization.ipynb`, `05_extra_credit.ipynb`
- `logs/clustering_metrics.csv`, `logs/augmentation_ablation.csv`
- `logs/figures/final_comparison_grid.png` (the hero figure)
- All individual comparison plots in `logs/figures/`

#### Phase Gate Checks
- 9 comparison grids exist (`resnet18`, `vit_tiny`, `backbone_ablation` across all 3 tasks), properly formatted.
- t-SNE plots exist for perplexity 5, 30, and 50
- `logs/clustering_metrics.csv` calculates metrics across all 3 label sets for both ResNet and ViT models.
- Augmentation ablation plot has ≥4 data points (one per variant)
- SIFT/ORB accuracy computed and in results table

---

### 4.5 Submittability Gates (Parallel Safety Net)

At any point time pressure becomes critical, the project is submittable at these checkpoints:

| Checkpoint | What exists | What reviewer sees |
|---|---|---|
| **After Phase 2a** | SimCLR trained, KNN result, smoke viz, backbone demo, data EDA | 1 SSL method, visualized, evaluated — minimal but valid |
| **After Phase 2b** | + MoCo v2 | 2-method comparison |
| **After Phase 2c** | + BYOL, full 3-method KNN table | Full SSL comparison, 3 smoke vizs |
| **After Phase 3** | Complete results table, all protocols | Top-class submission |
| **After Phase 4** | Extra credit, polished viz grid | Outstanding submission |

**If time expires mid-phase:** Commit current state, run submission hygiene (Section 8), push. A clean partial result is better than a messy complete one.

---

## 5. Coding Standards Summary

- **Language:** Python 3.10+, Jupyter notebooks
- **Training:** invoked via `!python scripts/` from notebook cells; heavy compute never inside notebook kernel
- **Type hints:** on every function signature; **Docstrings:** Google style
- **Logging:** `import logging` always; never `print()` in production code
- **Reproducibility:** `set_seed(42)` at every notebook/script entry point
- **Device:** always `torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- **No magic numbers:** all hyperparameters in a `Config` dataclass
- **Max function length:** 40 lines; **Error handling:** try/except with safe fallback return

---

## 6. Docker Strategy

| | Dockerfile.cpu | Dockerfile.gpu |
|---|---|---|
| Base image | python:3.10-slim | nvidia/cuda:12.1-runtime-ubuntu22.04 |
| Use when | GPU unavailable | NVIDIA GPU with drivers installed |

Run `docker/test_docker.sh` once to determine which works on your machine.

---

## 7. This Planning Conversation's Deliverables

This conversation creates all scaffolding files and then ends. Final output is the Global Orchestrator spawn prompt.

**`.agents/rules/` (5 files)** | **`.agents/skills/` (12 files)** | **`.agents/templates/` (6 files)**
**`modules/` (6 × 3 = 18 skeleton files)** | **`logs/` (5 phase log files)** | **`docker/` (3 files)**
**Root level:** `implementation_plan.md`, `CHANGELOG.md`, `README.md`, `.gitignore`

---

## 8. Submission Checklist + Hygiene

### 8.1 Pre-push Cleanup (Mandatory — Not Optional)

**Step 1 — Add `.gitignore` entries** (these must be present before final push):
```gitignore
# Agent scaffolding — never expose to reviewer
.agents/

# Agent logs and session reports — internal only
logs/phase-*.log.md
logs/phase-*-dev-*-report.md
logs/phase-*-handoff.md
implementation_plan.md

# Data and compute artifacts
data/
checkpoints/
__pycache__/
*.pyc
.ipynb_checkpoints/
```

**What IS committed (visible to reviewer):**
```
✅ notebooks/           — all 5-8 Jupyter notebooks, cleared outputs re-run top-to-bottom
✅ modules/             — all Python source code
✅ scripts/             — viz_utils.py, train_*.py, download_checkpoints.sh
✅ docker/              — Dockerfile.cpu, Dockerfile.gpu, test_docker.sh
✅ tests/               — pytest suite
✅ logs/figures/        — ALL plot PNGs (the main visual deliverables)
✅ logs/results_table.csv
✅ logs/clustering_metrics.csv
✅ logs/augmentation_ablation.csv
✅ requirements.txt
✅ README.md
✅ .gitignore
✅ CHANGELOG.md
```

**Step 2 — Checkpoint handling** (reviewers must be able to verify results):
- Upload all `.pt` checkpoint files to **Google Drive** (or HuggingFace Hub) with public read access
- `scripts/download_checkpoints.sh` downloads all checkpoints to `checkpoints/` from the hosted URL
- `README.md` includes: "To reproduce results, run `bash scripts/download_checkpoints.sh` first"
- Reviewer can then re-run any notebook top-to-bottom and get matching numbers

**Step 3 — Clean repo review pass** (do this before `git push`):
- Run `git status` — confirm no `.agents/`, no `logs/*.log.md`, no `data/`, no `checkpoints/` in staging
- Run `git ls-files` — audit every committed file; nothing internal should appear
- Spot-check: would a reviewer opening this repo understand immediately what to run? If NO — improve README

### 8.2 Final Quality Checks
- [ ] All notebooks: `Kernel → Restart & Clear Output` then re-run top-to-bottom without errors
- [ ] `requirements.txt` matches the actual packages used (run `pip freeze` and prune)
- [ ] `README.md` has: project overview, setup instructions, `download_checkpoints.sh` step, how to reproduce each notebook
- [ ] `results_table.csv` committed and matches notebook output cells
- [ ] All `logs/figures/*.png` committed — this is the reviewer's visual evidence
- [ ] `docker/Dockerfile.gpu` tested and working end-to-end
- [ ] Code pushed to **designated ERIC Robotics GitHub repository** (not a personal fork)
- [ ] Submission within 4-day deadline from assignment acceptance

---

## 9. Timeline Estimate

| Phase | Estimated Duration | Bottleneck | Submittable After? |
|---|---|---|---|
| Planning (this chat) | 1–2 hours | — | No |
| Phase 0: Backbone | 2–3 hours | ViT-Tiny via timm | No |
| Phase 1: Data | 3–4 hours | Manual label review (~1 hr human time) | No |
| Phase 2a: SimCLR | 2–3 hours | Training time (~1–2 hrs GPU) | **Yes ✅** |
| Phase 2b: MoCo v2 | 2–3 hours | Training time | **Yes ✅** |
| Phase 2c: BYOL | 2–3 hours | Training time | **Yes ✅** |
| Phase 3: Finetune | 2–3 hours | Running all protocol combinations | **Yes ✅** |
| Phase 4: Polish + Extra Credit | 3–4 hours | Augmentation ablation (4 runs) | **Yes ✅** |
| Final hygiene + submit | 1–2 hours | Notebook cleanup, README | — |
| **Total** | **~20–27 hours** | **Fits within 4-day deadline** | |
