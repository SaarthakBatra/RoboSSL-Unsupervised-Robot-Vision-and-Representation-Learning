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
- Auto-label frames (blur score + pose distance → 5 classes), manual review widget
- Final labeled set: `data/processed/reviewed_labels.csv` — **hard cap: ≤500 total rows**
- Build `DataLoader` objects: unlabeled (pretraining), labeled train/val/test (70/15/15)
- **Build `scripts/viz_utils.py`** — shared `plot_embeddings(embeddings, labels, method)` utility used by Phase 1 sanity check and Phase 2 smoke visualizations
- **Run embedding sanity check**: embed all frames with *untrained* ResNet-18 → t-SNE/PCA via `viz_utils.py` → save to `logs/figures/` → confirms the full visualization pipeline works end-to-end before any training begins

#### Labeling Strategy
**Step 1 — Auto-label:** Laplacian variance (blur) + pose distance (TUM ground truth) → quantile-bucketed 5 classes
**Step 2 — Manual Review:** Jupyter widget, 3×3 grid, keyboard shortcuts 0-4/Enter/S(skip)
**Step 3 — Final set:** reviewed → use `manual_label`; unreviewed → use `auto_label`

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
- `logs/figures/embedding_sanity_tsne.png`, `embedding_sanity_pca.png`

#### Phase Gate Checks
- `pytest tests/unit/data/ -v` → all green
- DataLoader tensor shape: `(B, 3, 224, 224)` single-view, `(B, 2, 3, 224, 224)` SSL pair
- **`assert len(pd.read_csv('data/processed/reviewed_labels.csv')) <= 500`** — hard cap ✅
- `reviewed_labels.csv` has ≥400 reviewed frames (floor) and ≤500 total rows (ceiling)
- `logs/figures/embedding_sanity_tsne.png` exists and is non-empty (viz pipeline confirmed ✅)
- All 4 augmentation variants produce visually correct outputs
- E2E smoke test passes with 50 frames

---

### PHASE 2 — SSL Module (Vertical Slices — Parallel-Ready)
**Owner:** Phase 2 Orchestrator + SSL Dev Agent
**Depends on:** Phase 0 + Phase 1

**Design principle:** Each SSL method is a **complete vertical slice** — train → smoke viz → KNN probe — before moving to the next. At the end of each slice, the project is in a submittable state. This eliminates the risk of reaching the deadline with 3 half-trained models and no results.

#### Sub-phase 2a — SimCLR (Priority 1)
- Implement SimCLR: `modules/ssl/simclr.py` + projection head + NT-Xent loss
- Train for 50–100 epochs via `!python scripts/train_simclr.py`
- **Smoke visualization**: frozen SimCLR embeddings → t-SNE/PCA via `viz_utils.py` → `logs/figures/simclr_tsne_epoch_N.png`
- KNN probe on frozen embeddings → record accuracy in `logs/results_table.csv`
- **🟢 SUBMITTABLE CHECKPOINT A** — 1 SSL method fully trained + evaluated + visualized

#### Sub-phase 2b — MoCo v2 (Priority 2)
- Implement MoCo v2: `modules/ssl/mocov2.py` + momentum queue (4096 keys) + EMA encoder
- Train → smoke viz → KNN probe → update `logs/results_table.csv`
- **🟢 SUBMITTABLE CHECKPOINT B** — 2 SSL methods compared

#### Sub-phase 2c — BYOL (Priority 3)
- Implement BYOL: `modules/ssl/byol.py` + online/target networks + predictor
- Train → smoke viz → KNN probe → update `logs/results_table.csv`
- **🟢 SUBMITTABLE CHECKPOINT C** — full 3-method comparison

#### Method Parameters
| Method | Projection Head | Loss | Key Risk |
|---|---|---|---|
| SimCLR | Linear(512,2048)→ReLU→Linear(2048,128) | NT-Xent τ=0.07 | Needs large batch for negatives |
| MoCo v2 | Linear(512,128)→ReLU→Linear(128,128) | InfoNCE, queue=4096 | Queue stale if LR too high |
| BYOL | Linear(512,4096)→BN→ReLU→Linear(4096,256) + predictor | MSE on normalized | Collapse if EMA momentum wrong |

#### Shared Infrastructure
- `modules/ssl/trainer.py` — shared training loop
- `modules/ssl/losses.py` — NT-Xent + BYOL loss
- `modules/ssl/__init__.py` — exports `get_encoder(method, checkpoint_path) -> nn.Module`
- `scripts/train_{simclr,mocov2,byol}.py`

#### Outputs
- `checkpoints/{simclr,mocov2,byol}_resnet18_epoch_N.pt` (backbone weights only)
- `logs/ssl_training_{simclr,mocov2,byol}.json` — loss curves
- `logs/figures/{simclr,mocov2,byol}_smoke_tsne.png` — smoke visualizations
- `logs/results_table.csv` — KNN accuracy populated progressively
- `notebooks/02_ssl_pretraining.ipynb` — training + per-method smoke viz cells

#### Phase Gate Checks
- All 3 methods train for 10 epochs without NaN loss
- Loss decreasing over 10 epochs for all methods
- Checkpoints save and reload correctly (`get_encoder()` loads without error)
- `logs/figures/` contains 3 smoke viz PNGs
- KNN accuracy for all 3 methods in `results_table.csv` and > random baseline (20%)
- `pytest tests/unit/ssl/ -v` → all green

---

### PHASE 3 — Fine-tuning Module
**Owner:** Phase 3 Orchestrator + Finetune Dev Agent
**Depends on:** Phase 0 + Phase 1 + Phase 2

> **Note:** KNN probe results are already in `results_table.csv` from Phase 2. Phase 3 adds linear probe + full fine-tune only, then completes the results table.

#### Scope
- Implement **linear probe**: train a single linear layer on frozen embeddings
- Implement **full fine-tune**: update all weights end-to-end, lower LR
- Implement **from-scratch baseline**: same backbone, random init, full supervised training
- Populate `results_table.csv` to completion: all 4 methods × 3 protocols

#### Evaluation Matrix
| | KNN (Phase 2) | Linear | Full Fine-tune |
|---|---|---|---|
| Scratch | — | ✅ (Phase 3) | ✅ (Phase 3) |
| SimCLR | ✅ (Phase 2) | ✅ (Phase 3) | ✅ (Phase 3) |
| MoCo v2 | ✅ (Phase 2) | ✅ (Phase 3) | ✅ (Phase 3) |
| BYOL | ✅ (Phase 2) | ✅ (Phase 3) | ✅ (Phase 3) |

#### Outputs
- `modules/finetune/probing.py` — linear probe
- `modules/finetune/finetuner.py` — full fine-tune loop
- `modules/finetune/baseline.py` — from-scratch training
- `logs/results_table.csv` — fully completed
- `notebooks/03_finetuning.ipynb`

#### Phase Gate Checks
- `results_table.csv` has 4 rows × 3 protocol columns, all cells populated
- All SSL KNN accuracies > scratch KNN (SSL representations must beat random init baseline)
- Full fine-tune accuracy > linear probe accuracy for all SSL methods
- `pytest tests/unit/finetune/ -v` → all green

---

### PHASE 4 — Polish Visualization + Extra Credit
**Owner:** Phase 4 Orchestrator + Visualization Dev Agent + Metrics Dev Agent
**Depends on:** Phase 3

> **This phase is a polish pass, not a build-from-zero pass.** Smoke visualizations already exist from Phase 2. `scripts/viz_utils.py` already exists from Phase 1. Phase 4 adds: perplexity sweep, final comparison grid, clustering metrics, SIFT/ORB, augmentation ablation.

#### Phase 4a — Polished Visualization (`notebooks/04_visualization.ipynb`)

**t-SNE with perplexity sweep (5, 30, 50):** Show all 3 perplexities, explain which reveals what.

**Final comparison grid (the main deliverable):**
```
         Scratch    SimCLR    MoCo v2    BYOL
PCA:     [plot]     [plot]    [plot]     [plot]
t-SNE:   [plot]     [plot]    [plot]     [plot]
```
All plots: consistent color scheme, fixed random seed, labeled axes, clear titles.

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
- `logs/figures/final_comparison_grid.png` exists, is 4×2 panels, all non-blank
- t-SNE plots exist for perplexity 5, 30, and 50
- Silhouette scores all in `[-1, 1]`, Davies-Bouldin all `> 0`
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
