# ERIC Robotics — Master Implementation Plan
### Unsupervised Representation Learning + Core Vision Checks

> **Document Owner:** Planning Conversation (this chat)
> **Status:** DRAFT — Awaiting Approval
> **Last Updated:** 2026-07-06

---

## 1. Project Goal

Build a top-class submission for ERIC Robotics' selection test on **Unsupervised (Self-Supervised) Representation Learning**. The project will:

- Pretrain visual representations on ≤500 unlabeled frames from TUM RGB-D (`fr1/desk`)
- Implement **three SSL methods**: SimCLR, MoCo v2, BYOL — compared side by side
- Fine-tune with **three evaluation protocols**: KNN probe, linear probe, full fine-tune
- Compare against a from-scratch baseline
- Visualise embeddings with **t-SNE and PCA**
- Complete **all four extra credit items**
- Use **ResNet-18** as primary backbone + **ViT-Tiny** as a secondary ablation
- Deliver in **Jupyter notebooks** committed to GitHub

---

## 2. Agent Hierarchy & Workflow

### 2.1 Conversation Roles

```
┌─────────────────────────────────────────────────────────┐
│    PLANNING CONVERSATION (this chat)                    │
│    Role: Creates ALL .agent files, templates,           │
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
Writes .agent/skills/<module>-agent.md       etc.
Gives 3-line spawn prompt                    
   │
   ▼
Dev Agent (new chat, ⚙️ DEVELOPMENT tier — use fast/cheap model)
Reads spec.md + all rules
Implements module
Writes session report to logs/
```

### 2.2 Golden Rules (Hardcoded in `.agent/rules/`)

**Rule A — Hub-and-Spoke (Never Chain):**
- You ALWAYS return to the Global Orchestrator between every phase
- Phase orchestrators are scoped specialists; Global Orchestrator holds the full picture
- Never spawn Phase N+1 Orchestrator from Phase N Orchestrator — always go via the hub

**Rule B — Filesystem as Message Bus:**
- Nothing important lives only in chat
- Every decision, instruction, output → written to a file before session ends
- Inter-agent communication = files in repo, not copy-pasted chat messages

**Rule C — Minimal Spawn Prompts:**
- Phase orchestrators write full dev agent instructions to `.agent/skills/<module>-agent.md` FIRST
- Spawn prompt you paste into new chat is always exactly 3 lines:
  ```
  You are the [Module] Development Agent for the ERIC Robotics project.
  Read `.agent/rules/global.md` first, then read `.agent/skills/<module>-agent.md` for your full instructions.
  Do not write any code until you have read both files completely.
  ```

**Rule D — Phase Gate Before Advancing:**
- Phase orchestrator produces a Phase Gate Checklist before any phase is declared complete
- You manually verify all gate checks
- Only after confirming "gate passed" to Global Orchestrator does the next phase begin

**Rule E — Session Report (Mandatory on Every Session End):**
- Every dev agent session ends by writing a report to `logs/phase-N-dev-<module>-report.md`
- Format defined in `.agent/templates/session-report-template.md`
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
├── .agent/
│   ├── rules/
│   │   ├── global.md                    ← FIRST file every agent reads
│   │   ├── workflow-protocol.md         ← Hybrid spec + phase-wise log format
│   │   ├── coding-standards.md          ← Python/Jupyter/ML code rules
│   │   ├── architecture.md             ← Module DAG + import contracts
│   │   └── testing-standards.md        ← Gate conditions per phase
│   │
│   ├── skills/
│   │   ├── global-orchestrator.md      ← Global Orchestrator spawn prompt (THIS CHAT'S OUTPUT)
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
│       ├── spec-template.md            ← Module spec skeleton (all fields TBD)
│       ├── graph-template.md           ← Data flow + dependency + decision graph
│       ├── readme-template.md          ← Human narrative format
│       ├── session-report-template.md  ← Dev agent mandatory end-of-session report
│       ├── handoff-template.md         ← Phase orchestrator end-of-phase handoff doc
│       └── phase-gate-template.md      ← Phase gate checklist format
│
├── modules/
│   ├── backbone/                       ← Phase 0
│   │   ├── spec.md                     (skeleton → Phase 0 Orch fills)
│   │   ├── graph.md                    (skeleton)
│   │   └── README.md                   (skeleton)
│   ├── data/                           ← Phase 1
│   │   ├── spec.md / graph.md / README.md
│   ├── ssl/                            ← Phase 2
│   │   ├── spec.md / graph.md / README.md
│   ├── finetune/                       ← Phase 3
│   │   ├── spec.md / graph.md / README.md
│   ├── visualization/                  ← Phase 4a
│   │   ├── spec.md / graph.md / README.md
│   └── metrics/                        ← Phase 4b
│       ├── spec.md / graph.md / README.md
│
├── logs/
│   ├── phase-0.log.md                  ← Phase 0 event + decision log
│   ├── phase-1.log.md
│   ├── phase-2.log.md
│   ├── phase-3.log.md
│   └── phase-4.log.md
│   (dev agent session reports added here as: phase-N-dev-<module>-report.md)
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── e2e/
│       └── smoke_test.py               ← 50-frame full pipeline validator
│
├── notebooks/                          ← Final Jupyter deliverables (populated during dev)
│
├── data/                               ← Raw + processed (gitignored)
├── checkpoints/                        ← Saved model weights (gitignored)
│
├── docker/
│   ├── Dockerfile.cpu
│   ├── Dockerfile.gpu
│   └── test_docker.sh
│
├── implementation_plan.md              ← This file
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
- Output embedding dimensions documented in spec: ResNet-18 → 512d, ViT-Tiny → 192d

#### Inputs
- None (no dependency on other modules)

#### Outputs
- `modules/backbone/__init__.py` — exports `get_backbone()`
- `modules/backbone/resnet.py` — ResNet-18 wrapper
- `modules/backbone/vit.py` — ViT-Tiny wrapper
- `modules/backbone/config.py` — `BackboneConfig` dataclass
- `tests/unit/backbone/` — unit tests
- `notebooks/00_backbone_demo.ipynb` — shows both backbones working

#### Backbone Comparison (for spec)

| | ResNet-18 | ViT-Tiny |
|---|---|---|
| Params | ~11M | ~5M |
| Output dim | 512 | 192 |
| Speed | Fast | Moderate |
| Role | Primary (all 3 SSL methods) | Ablation only (best SSL method) |
| Strength | Reliable, well-understood | Shows modern awareness |
| Weakness | Older architecture | Needs more data to shine |

#### Phase Gate Checks
- `pytest tests/unit/backbone/ -v` → all green
- `from modules.backbone import get_backbone; get_backbone('resnet18')` → no error
- `from modules.backbone import get_backbone; get_backbone('vit_tiny')` → no error
- Embedding shapes verified: ResNet-18(x) → (B, 512), ViT-Tiny(x) → (B, 192)
- `modules/backbone/spec.md` has no TBD fields

---

### PHASE 1 — Data Module
**Owner:** Phase 1 Orchestrator + Data Dev Agent
**Depends on:** Phase 0 (backbone spec, for embedding dimension awareness)

#### Scope
- Download TUM RGB-D `fr1/desk` sequence
- Extract RGB frames, apply uniform temporal stride → ≤500 frames
- Build augmentation pipeline (SimCLR-standard + 3 ablation variants)
- Auto-label frames (blur score + pose distance bucketing → 5 classes)
- Manual label review via Jupyter widget (accept / reassign / flag uncertain)
- Final labeled split: `reviewed_labels.csv` with `[frame_path, auto_label, manual_label, is_reviewed]`
- Build `DataLoader` objects: unlabeled (pretraining), labeled train/val/test

#### Labeling Strategy (3-step pipeline)

**Step 1 — Auto-label (fully automatic):**
- Blur score: Laplacian variance → `sharp / medium / blurry`
- Pose distance: TUM ground truth `{tx,ty,tz}` magnitude → `near / mid / far`
- Combined: quantile-flatten to 5 classes (0–4)

**Step 2 — Manual Review (Jupyter widget):**
- 3×3 grid of frames with auto-labels shown
- Keyboard shortcuts: 0-4 to reassign class, Enter to accept, S to flag uncertain
- Uncertain frames excluded from labeled set
- Output: `reviewed_labels.csv`

**Step 3 — Final label set:**
- Reviewed frames: use `manual_label`
- Unreviewed frames: use `auto_label`
- Train/val/test split: 70/15/15

#### Augmentation Pipeline

| Variant | Transforms | Used For |
|---|---|---|
| Minimal | Crop + horizontal flip | Ablation baseline |
| SimCLR Standard | Crop + flip + color jitter + grayscale | Primary SSL training |
| SimCLR + Blur | Above + Gaussian blur | Default for BYOL/MoCo |
| Aggressive | Above + solarization + rotation | Ablation upper bound |

#### Inputs
- TUM fr1/desk download (~590 MB)

#### Outputs
- `modules/data/dataset.py` — `TUMDataset`, `LabeledTUMDataset`
- `modules/data/transforms.py` — all augmentation variants
- `modules/data/labeling.py` — auto-label functions
- `modules/data/dataloader.py` — `get_dataloaders()` factory
- `data/processed/reviewed_labels.csv`
- `notebooks/01_data_exploration.ipynb` — EDA + sample frames
- `notebooks/01b_label_review.ipynb` — manual review widget
- `tests/unit/data/`

#### Phase Gate Checks
- `pytest tests/unit/data/ -v` → all green
- DataLoader produces tensors of shape `(B, 3, 224, 224)` for RGB
- `reviewed_labels.csv` exists with ≥400 reviewed frames
- All 4 augmentation variants produce visually correct outputs (shown in notebook)
- E2E smoke test passes with 50 frames

---

### PHASE 2 — SSL Module
**Owner:** Phase 2 Orchestrator + SSL Dev Agent
**Depends on:** Phase 0 (backbone) + Phase 1 (data)

#### Scope
- Implement SimCLR, MoCo v2, BYOL — each owning its own projection head
- Shared training loop infrastructure (trainer, loss logger, checkpoint saver)
- Run each method for 50–100 epochs, save checkpoints + loss curves
- Training is invoked from notebook via `!python` subprocess call (Jupyter-first)

#### Method Breakdown

**SimCLR:**
- Projection head: Linear(512, 2048) → ReLU → Linear(2048, 128)
- Loss: NT-Xent (temperature τ=0.07)
- Batch size: 128 (feasible on single GPU)
- LR schedule: Cosine annealing
- Key risk: needs large effective batch for negatives → mitigate with batch accumulation

**MoCo v2:**
- Projection head: Linear(512, 128) → ReLU → Linear(128, 128)
- Memory queue: 4096 negative keys
- Momentum encoder EMA: m=0.999
- LR schedule: Cosine annealing
- Key advantage: memory-efficient, works well on single GPU

**BYOL:**
- Online projection head: Linear(512, 4096) → BN → ReLU → Linear(4096, 256)
- Online predictor: Linear(256, 4096) → BN → ReLU → Linear(4096, 256)
- Target network: EMA of online network, momentum=0.996
- Key risk: collapse if EMA momentum wrong → start m=0.996, batch≥64
- No negatives needed

#### Outputs Per Method
- `modules/ssl/{simclr,mocov2,byol}.py` — method implementations
- `modules/ssl/trainer.py` — shared training loop
- `modules/ssl/losses.py` — NT-Xent + BYOL loss
- `checkpoints/{simclr,mocov2,byol}_epoch_N.pt`
- `logs/ssl_training_{simclr,mocov2,byol}.json` — loss curves
- `notebooks/02_ssl_pretraining.ipynb` — training invocation + loss curve display

#### Phase Gate Checks
- All 3 methods train without NaN loss for 10 epochs (smoke test)
- Loss strictly decreases over 10 epochs for all methods
- Checkpoints save and load correctly
- Embeddings from checkpoint are L2-normalised and finite
- `pytest tests/unit/ssl/ -v` → all green

---

### PHASE 3 — Fine-tuning Module
**Owner:** Phase 3 Orchestrator + Finetune Dev Agent
**Depends on:** Phase 0 (backbone) + Phase 1 (data) + Phase 2 (SSL checkpoints)

#### Scope
- Implement 3 evaluation protocols for each of 3 SSL methods + scratch baseline
- From-scratch baseline: same backbone, trained end-to-end from random init on labeled data

#### Evaluation Protocols

| Protocol | Description | What it shows |
|---|---|---|
| KNN Probe | k-nearest neighbours on frozen embeddings, no training | Zero-param baseline; pure representation quality |
| Linear Probe | Train only a linear classifier on frozen embeddings | Can features linearly separate classes? |
| Full Fine-tune | Update all weights, small LR | Maximum accuracy; how well SSL initialises full training |

#### Outputs
- `modules/finetune/probing.py` — KNN + linear probe
- `modules/finetune/finetuner.py` — full fine-tune training loop
- `modules/finetune/baseline.py` — from-scratch training
- `logs/results_table.csv` — accuracy per method × protocol
- `notebooks/03_finetuning.ipynb` — training invocation + results table display

#### Phase Gate Checks
- KNN probe accuracy > random baseline (random = 1/num_classes ≈ 20%)
- All 3 evaluation protocols produce valid accuracy values in (0, 1)
- `results_table.csv` has 4 rows × 3 columns (scratch + 3 SSL methods × 3 protocols)
- `pytest tests/unit/finetune/ -v` → all green

---

### PHASE 4 — Visualization + Metrics Module (Extra Credit)
**Owner:** Phase 4 Orchestrator + Visualization Dev Agent + Metrics Dev Agent
**Depends on:** Phase 3 (embeddings + fine-tuned models)

#### Phase 4a — Visualization

**t-SNE:**
- Run at perplexity: 5, 30, 50 (show all 3, random seed fixed)
- Plot 6 variants: scratch / SimCLR / MoCo / BYOL / best-SSL-frozen / best-SSL-finetuned
- Color points by pseudo-label class

**PCA:**
- Show top 2 principal components
- Same 6 variants as t-SNE
- Intuitive explanation: PCA captures global variance (are embeddings spread out?), t-SNE reveals local clusters

**Comparison Layout:**
```
Row 1 (PCA):   Scratch | SimCLR | MoCo | BYOL
Row 2 (t-SNE): Scratch | SimCLR | MoCo | BYOL
```

#### Phase 4b — Metrics + Extra Credit

**Clustering Metrics (on frozen SSL embeddings):**
- Silhouette Score (higher = better, range [-1, 1])
- Davies-Bouldin Index (lower = better)
- Calinski-Harabasz Score (higher = better)
- Computed for: scratch / each SSL method / fine-tuned

**Classical Descriptors vs. CNN:**
- SIFT → VLAD-aggregated descriptor → accuracy on labeled set
- ORB → VLAD-aggregated descriptor → accuracy on labeled set
- Compare table: SIFT | ORB | SimCLR frozen | BYOL frozen | fine-tuned

**Augmentation Ablation Study:**
- Train SimCLR with each of 4 augmentation variants (Minimal → Aggressive)
- Plot: augmentation complexity vs. downstream KNN accuracy
- Expected result: more augmentation → better representations (until a point)

#### Outputs
- `notebooks/04_visualization.ipynb` — all t-SNE + PCA plots
- `notebooks/05_extra_credit.ipynb` — clustering metrics + SIFT/ORB + augmentation ablation
- `logs/clustering_metrics.csv`
- `logs/augmentation_ablation.csv`
- All plots saved as `.png` in `logs/figures/`

#### Phase Gate Checks
- All plots saved as PNGs with correct filenames
- Silhouette scores in [-1, 1] for all methods
- Davies-Bouldin > 0 for all methods
- Augmentation ablation plot shows ≥3 data points
- SIFT/ORB accuracy is computed and in results table

---

## 5. Coding Standards Summary

- **Language:** Python 3.10+, Jupyter notebooks
- **Training:** invoked via `!python` subprocess from notebook cells; heavy compute never runs inside notebook kernel
- **Type hints:** on every function signature
- **Docstrings:** Google style on every function
- **Logging:** `import logging` always; never `print()` in production code
- **Reproducibility:** `torch.manual_seed(42)`, `np.random.seed(42)`, `random.seed(42)` in every notebook/script entry point
- **Device:** always `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
- **No magic numbers:** all hyperparameters in a `Config` dataclass
- **Max function length:** 40 lines
- **Error handling:** every failable function wrapped in try/except with safe fallback return

---

## 6. Docker Strategy

Both Dockerfiles created. User runs `docker/test_docker.sh` once to determine which works on their machine.

| | Dockerfile.cpu | Dockerfile.gpu |
|---|---|---|
| Base image | python:3.10-slim | nvidia/cuda:12.1-runtime-ubuntu22.04 |
| Use when | GPU unavailable | NVIDIA GPU with drivers installed |
| Training speed | Baseline | ~10x faster |

---

## 7. This Planning Conversation's Deliverables

This conversation creates exactly the following files and then ends:

**`.agent/rules/` (5 files)**
**`.agent/skills/` (12 files — 1 global orch + 5 phase orchs + 6 dev agent skeletons)**
**`.agent/templates/` (6 files)**
**`modules/` (6 × 3 = 18 skeleton files)**
**`logs/` (5 phase log files)**
**`docker/` (3 files)**
**Root level:** `implementation_plan.md`, `CHANGELOG.md`, `README.md`

**Final output of this conversation:**
> A clearly formatted spawn prompt for the **Global Orchestrator** — the text you paste into a new Antigravity chat to begin active development. The Global Orchestrator reads this implementation plan and all `.agent/rules/` files as its first action.

**Total files created by this conversation: ~52**

---

## 8. Submission Checklist (Final Product)

- [ ] All 5 Jupyter notebooks polished with clean outputs (re-run top-to-bottom before commit)
- [ ] `requirements.txt` (or `environment.yml`) at repo root
- [ ] `README.md` explains how to reproduce results
- [ ] All 3 SSL method checkpoints referenced (stored in `checkpoints/`, gitignored — use Git LFS or document download)
- [ ] `results_table.csv` committed to repo
- [ ] All plot PNGs committed to `logs/figures/`
- [ ] `docker/Dockerfile.gpu` tested and working
- [ ] Code committed to the designated ERIC Robotics GitHub repository (not a personal fork)

---

## 9. Timeline Estimate

| Phase | Estimated Duration | Bottleneck |
|---|---|---|
| Planning (this chat) | 1–2 hours | — |
| Phase 0: Backbone | 2–3 hours | ViT-Tiny integration via timm |
| Phase 1: Data | 3–4 hours | Manual label review (~1 hour human time) |
| Phase 2: SSL | 4–6 hours | Training time per method (~1–2 hrs each on GPU) |
| Phase 3: Finetune | 2–3 hours | Running all protocol × method combinations |
| Phase 4: Viz + Metrics | 3–4 hours | Augmentation ablation (4 training runs) |
| Polish + Submit | 2–3 hours | Notebook cleanup, README writing |
| **Total** | **~20–25 hours** | Fits within 4-day deadline |
