# Phase 4 Event Log — Visualization & Metrics Module

This file logs all architectural decisions, milestones, bugs, and checkpoints for Phase 4.
Entries follow the format defined in `.agents/rules/workflow-protocol.md`.

---
## [2026-07-10 09:35] DECISION: Visualization Utility Encapsulation and Data Looping
**Agent:** Visualization Developer
**Type:** DECISION

**Description:**
Decided to encapsulate visualization logic in `modules/visualization/utils.py` and handle label iteration externally.

**Details:**
Instead of looping over the three labels (motion, depth, exposure) inside the visualization library functions, the API contract is simplified to accept a single label tensor. The external script (`04_visualization.ipynb`) will handle iteration. Additionally, visualization utilities were placed strictly inside the module rather than in a global scripts folder to adhere to architectural encapsulation rules.

---
## [2026-07-10 09:35] MILESTONE: Visualization Module API Created
**Agent:** Visualization Developer
**Type:** MILESTONE

**Description:**
The core APIs (`create_comparison_grid`, `create_ablation_grid`, `plot_tsne_sweep`) and unit tests for the Visualization Module were successfully implemented.

**Details:**
Code follows the `get_2d_pca` and `get_2d_tsne` abstraction. Pending user confirmation and execution of unit tests via `pytest tests/unit/visualization/ -v`.

---
## [2026-07-10 09:40] MILESTONE: Visualization Notebook Created
**Agent:** Visualization Developer
**Type:** MILESTONE

**Description:**
Created `notebooks/04_visualization.ipynb` to load data, extract embeddings, and generate final grids.

**Details:**
The notebook successfully encapsulates data loading (using `modules.data.get_dataloaders`), model loading (using `modules.ssl.get_encoder`), and plotting loop for all pseudo-labels, outputting to `logs/figures/`.
---
---
## [2026-07-10 10:15] BUG: Dataloader relative paths execution error
**Agent:** Metrics Developer
**Type:** BUG

**Description:**
`05_extra_credit.ipynb` execution from `notebooks/` cwd caused global `DataConfig` path `data/raw/tum_rgbd` to resolve to empty dataloader.

**Details:**
Fix implemented by checking if `os.path.basename(os.getcwd()) == 'notebooks'` and running `os.chdir('..')` at the beginning of the notebook to reset context to the root path without breaking generic modules.

---
## [2026-07-10 10:15] BUG: KeyError for labels in evaluate_vlad_baseline
**Agent:** Metrics Developer
**Type:** BUG

**Description:**
`KeyError` when looking up `image_path` and `motion` in `data/processed/reviewed_labels.csv`.

**Details:**
Fixed by inspecting the CSV file which has headers `frame_path`, `motion_label`, `depth_label`, `exposure_label`. Updated column indexing string interpolation in `modules/metrics/core.py`.

---
## [2026-07-10 10:15] MILESTONE: Metrics Module Execution Confirmed Complete
**Agent:** Metrics Developer
**Type:** MILESTONE

**Description:**
User successfully executed the end-to-end `05_extra_credit.ipynb` containing VLAD baseline and SimCLR data augmentation ablation studies.

**Details:**
`modules/metrics/spec.md` updated to `status: complete`.

---
## [2026-07-10 12:16] MILESTONE: Metrics Module Refinements Complete
**Agent:** Metrics Developer
**Type:** MILESTONE

**Description:**
Fixed the label misalignment bug in 05_extra_credit.ipynb and the path creation bug in core.py. Unit tests created and verified. Plotting added.

**Details:**
All requirements for the metrics module successfully implemented, clustering metrics computed, VLAD baselines evaluated, and augmentation ablation study run and plotted using pandas/matplotlib. Unit tests for metrics bounds and VLAD shapes implemented and passed.
