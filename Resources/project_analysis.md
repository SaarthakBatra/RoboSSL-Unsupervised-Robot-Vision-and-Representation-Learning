# 🤖 ERIC Robotics — Project Analysis & Strategy
### Unsupervised Representation Learning + Core Vision Checks

---

> [!IMPORTANT]
> **Context**: This is a **job/internship selection test**. You are not just being graded on correctness — you are being evaluated as a candidate. Every design decision should be defensible, every plot should tell a story, and the code should read like something a senior ML engineer would write.

---

## 📋 1. What the Assignment Actually Expects

The assignment has **three mandatory components** and **four extra credit components**.

### Mandatory Pipeline
```
Unlabeled data (≤500 frames)
        ↓
  [Pretraining] — SimCLR / BYOL / MoCo / k-means
        ↓
  [Embeddings] — learned visual representations
        ↓
  [Fine-tuning] — on ≤500 LABELED samples
        ↓
  [Comparison] — pretrained vs. from-scratch accuracy
        ↓
  [Visualization] — t-SNE or PCA of embeddings
```

### What They're Actually Testing

| What you submit | What they're evaluating |
|---|---|
| Pretraining code | Can you implement non-trivial SSL from scratch? |
| Fine-tune vs. scratch comparison | Do you understand the *value* of SSL? |
| Visualizations | Can you communicate results clearly? |
| Code structure | Are you a professional engineer? |
| Write-up / comments | Can you explain why, not just how? |
| Extra credit | Are you going above and beyond? |

---

## 📦 2. Dataset Recommendation

### ✅ Recommended: TUM RGB-D — `fr1/desk` sequence

**Why `fr1/desk`?**
- ~615 frames at 30 fps (~22 seconds of footage) — easily subsampleable to 500
- Richly textured indoor desktop scene (books, cups, monitors, cables) → great for contrastive learning augmentations
- Has genuine depth variation (depth map available) — you can optionally use depth as an extra channel to impress reviewers
- Small download (~590 MB), manageable on a local machine
- Ground truth pose is available → you can manufacture pseudo-labels (scene types, motion magnitude) for the labeled fine-tuning phase

**Alternative: `fr2/xyz`** is better if you want *more* diversity (it's a longer, more varied trajectory) but the 1.3 GB size and 3600 frames require more aggressive subsampling.

**KITTI (outdoor driving)?** Avoid for this assignment — it's more complex to parse, requires larger downloads, and the evaluator likely expects indoor robotic scenes.

### How to Sample ≤500 Frames
- Strategy: **uniform temporal stride** (e.g., every 3rd frame from `fr1/desk` → ~200 clean, diverse frames)
- This avoids near-duplicate adjacent frames which would cause contrastive learning to trivially solve the task

---

## 🧠 3. SSL Method Analysis

### Overview of Candidates

#### SimCLR
| Attribute | Detail |
|---|---|
| **Core idea** | Pull augmented views of same image together, push all others apart |
| **Negative samples** | Yes — comes from the batch |
| **Batch size dependency** | **High** — needs large batches (≥256 ideally) for enough negatives |
| **Implementation difficulty** | ⭐⭐ (easiest — just encoder + projection head + NT-Xent loss) |
| **Memory cost** | Medium-high (batch-dependent) |
| **When to use** | Best for showcasing the foundational SSL idea |

#### MoCo v2 (Momentum Contrast)
| Attribute | Detail |
|---|---|
| **Core idea** | Maintain a queue of encoded negatives; use momentum encoder for stability |
| **Negative samples** | Yes — from the memory queue (decoupled from batch size!) |
| **Batch size dependency** | **Low** — can run with batch size 64 or even 32 |
| **Implementation difficulty** | ⭐⭐⭐ (moderate — queue management, EMA encoder update) |
| **Memory cost** | Low — queue is just feature vectors |
| **When to use** | Best for compute-constrained environments, most memory-efficient |

#### BYOL (Bootstrap Your Own Latent)
| Attribute | Detail |
|---|---|
| **Core idea** | Online network predicts target network's representation; no negatives needed |
| **Negative samples** | **No** — avoids collapse via exponential moving average of weights |
| **Batch size dependency** | Very low — robust to small batches |
| **Implementation difficulty** | ⭐⭐⭐ (moderate — two networks, EMA update, predictor head) |
| **Memory cost** | Medium (two encoder copies) |
| **When to use** | State-of-the-art representations; great for showing modern advances |

### 🎯 Recommended Strategy: **Implement All Three + Compare**

Since you're in a selection test, implementing **all three methods** is the strongest move. It shows:
1. Breadth of knowledge
2. Ability to design a fair comparison framework
3. Analytical reasoning about trade-offs

Structure the comparison as a single, reproducible pipeline:
```
datasets/
├── pretrain/   (unlabeled)
└── finetune/   (labeled)

models/
├── simclr.py
├── mocov2.py
├── byol.py
└── backbone.py  (shared ResNet)

train_ssl.py   --method [simclr|moco|byol]
finetune.py    --pretrained [path] | --scratch
evaluate.py
visualize.py
```

---

## 🏗️ 4. Backbone Architecture Analysis

### Option A: ResNet-18

| | |
|---|---|
| **Parameters** | ~11M |
| **Training time** | Fast (30-50 min SSL pretraining on GPU) |
| **Fine-tuning** | Very fast |
| **Memory** | Low |
| **Best for** | Proving the SSL concept cleanly; results are interpretable |
| **Weakness** | May plateau quickly; less impressive to senior researchers |

### Option B: ResNet-50

| | |
|---|---|
| **Parameters** | ~25M |
| **Training time** | Moderate (1-2 hours SSL pretraining) |
| **Memory** | Medium |
| **Best for** | Matches original SimCLR/BYOL papers — reviewers will recognize it |
| **Weakness** | Overkill for 500 frames; may overfit in fine-tuning |

### Option C: Vision Transformer (ViT-Small / ViT-Tiny)

| | |
|---|---|
| **Parameters** | ViT-Tiny: ~5M, ViT-Small: ~22M |
| **Training time** | Slower, needs more data for good representations |
| **Memory** | High (attention mechanism) |
| **Best for** | Shows awareness of modern architectures |
| **Weakness** | ViTs need larger datasets to shine; may underperform ResNet on 500 frames |

### 🎯 Recommended: **Hybrid Approach**

Use **ResNet-18 as the primary backbone** (clean, fast, sufficient) but implement a **ViT-Tiny comparison** as part of your ablation:

```
Primary:    ResNet-18 backbone → SimCLR / MoCo / BYOL
Ablation:   ViT-Tiny (via timm) → best-performing SSL method only
```

This gives you the best of both worlds:
- ResNet-18 produces reliable, interpretable results fast
- ViT-Tiny shows forward-looking awareness
- The comparison becomes a natural discussion point in your write-up

#### Implementation Tip
Use `timm` (PyTorch Image Models) for both:
```python
import timm
backbone = timm.create_model('resnet18', pretrained=False, num_classes=0)
# OR
backbone = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0)
```

---

## 🎨 5. Extra Credit Plan (All Four Items)

### ① Classical Descriptors: SIFT vs. ORB vs. CNN Embeddings

**Implementation:**
```python
import cv2
sift = cv2.SIFT_create()
orb  = cv2.ORB_create()

# For each image: extract keypoints → aggregate descriptors (e.g., VLAD or mean pooling)
# → reduce to same dim as CNN embedding → compare on downstream classification
```

**What to show:** A table comparing accuracy on the ≤500 labeled samples using:
- Raw SIFT descriptors (with PCA to reduce dim)
- Raw ORB descriptors
- Your SimCLR / BYOL embedding (frozen)
- Fine-tuned CNN

**Story to tell:** "Classical features are hand-crafted and brittle; learned representations capture semantics that generalize."

---

### ② t-SNE vs PCA — Both + Intuitive Explanation

**PCA:**
- Linear, fast, deterministic
- Preserves global structure (variance)
- Good for showing that embeddings are *spread out* and not degenerate

**t-SNE:**
- Non-linear, focuses on local neighborhood structure
- Better at revealing clusters
- Perplexity is a key hyperparameter (show multiple: 5, 30, 50)

**Suggested visualization layout:**
```
Row 1: PCA — [Scratch model]    [SSL pretrained]    [Fine-tuned]
Row 2: t-SNE — [Scratch model]  [SSL pretrained]    [Fine-tuned]
```

Color points by: pseudo-label (e.g., motion speed bucket, scene type)

---

### ③ Clustering Metrics

| Metric | What it measures | Direction |
|---|---|---|
| **Silhouette Score** | How similar a point is to its cluster vs. others | Higher = better (max 1.0) |
| **Davies-Bouldin Index** | Ratio of within-cluster scatter to between-cluster separation | Lower = better |
| **Calinski-Harabasz** | Bonus — ratio of between/within cluster dispersion | Higher = better |

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
```

Show these for: scratch embeddings, SSL embeddings (before fine-tuning), fine-tuned embeddings.

---

### ④ Data Augmentation Study for Contrastive Learning

In contrastive learning, the *choice of augmentations* is critical. Run an ablation:

| Augmentation Set | Description |
|---|---|
| **Minimal** | Only random crop + horizontal flip |
| **SimCLR Standard** | Crop + flip + color jitter + grayscale |
| **SimCLR + Blur** | Above + Gaussian blur |
| **Aggressive** | Above + solarization + rotation |

Plot: **augmentation complexity vs. downstream accuracy** (a simple line chart)

This is a concise, high-impact analysis that demonstrates real understanding of why contrastive learning works.

---

## 🖥️ 6. Environment: Local vs. Jupyter vs. Scripts

### ✅ Recommended: **Jupyter Notebook for deliverable + Python scripts for training**

| Component | Format | Reason |
|---|---|---|
| Data loading & EDA | Jupyter | Show sample frames inline |
| SSL pretraining | `.py` script | Long-running; runs via terminal |
| Fine-tuning | `.py` script | Same as above |
| Evaluation & visualization | Jupyter | Inline plots look professional |
| Final report | Jupyter | Everything in one place for reviewer |

**Practical structure:**
```
notebooks/
├── 01_data_exploration.ipynb
├── 02_ssl_pretraining_demo.ipynb   (show loss curves, a few batches)
├── 03_finetuning_comparison.ipynb
└── 04_visualizations_and_analysis.ipynb

src/
├── dataset.py
├── transforms.py
├── backbone.py
├── simclr.py
├── mocov2.py
├── byol.py
├── trainer.py
└── evaluate.py

scripts/
├── pretrain.py   (CLI entry point)
└── finetune.py   (CLI entry point)
```

**Why not only Jupyter?** Training SSL for 50-100 epochs inside a notebook is fragile. Use scripts for compute-heavy steps, then load checkpoints in notebooks for analysis.

---

## 🏆 7. What Makes a Top-Class Submission

### Code Quality Signals
- ✅ Clean, modular Python with type hints
- ✅ `argparse` or `hydra` for config management
- ✅ `tqdm` progress bars, proper logging
- ✅ Reproducibility: `random.seed`, `torch.manual_seed` set
- ✅ `requirements.txt` or `environment.yml`
- ✅ A clear `README.md` explaining how to reproduce

### Analysis Quality Signals
- ✅ Show loss curves for pretraining (not just final number)
- ✅ Compare **3 points**: from-scratch, SSL frozen, SSL fine-tuned
- ✅ Include confidence intervals or multiple seeds (even just 2 runs)
- ✅ All extra credit items implemented
- ✅ Write intuitive explanations alongside every plot

### Narrative Quality (What Sets You Apart)
The best submissions tell a **story**:
> "We hypothesized that self-supervised pretraining on unlabeled robotic frames would learn structure (depth, texture, motion) that transfers to downstream tasks. Here's what we found..."

---

## 📅 8. Recommended 4-Day Execution Timeline

| Day | Tasks |
|---|---|
| **Day 1** | Set up repo + env. Download `fr1/desk`. Build data pipeline (subsample, augmentations). Implement ResNet-18 backbone + projection head. Run SimCLR for 30 epochs to verify pipeline works. |
| **Day 2** | Implement MoCo v2 and BYOL. Run all three SSL methods for 50-100 epochs. Save checkpoints. Build fine-tuning pipeline + from-scratch baseline. Generate pseudo-labels for supervised task. |
| **Day 3** | Run augmentation ablation study. Implement SIFT/ORB comparison. Compute clustering metrics. Generate all t-SNE and PCA plots. Add ViT-Tiny ablation if time allows. |
| **Day 4** | Polish Jupyter notebooks. Write explanations for each result. Clean up code, add docstrings. Write `README.md`. Commit & push to repo. Final review pass. |

---

## 🔧 9. Required Libraries

```
torch>=2.0
torchvision
timm                    # ResNet/ViT backbones
numpy
scikit-learn            # clustering metrics, PCA
matplotlib
seaborn
opencv-python           # SIFT, ORB
tqdm
Pillow
```

**Optional (for better t-SNE):**
```
umap-learn              # UMAP — a faster, often better alternative to t-SNE
```

---

## ⚠️ 10. Key Pitfalls to Avoid

> [!WARNING]
> **Representation collapse**: BYOL can collapse if EMA momentum is too high early on. Start with momentum=0.996, batch_size≥64.

> [!WARNING]
> **Pseudo-label quality**: For the fine-tuning task, you need labels. Generate them carefully — e.g., use k-means on raw pixels or hand-label 10 scene categories from the TUM sequence.

> [!CAUTION]
> **Do NOT use the same 500 frames for both pretraining and labeled fine-tuning without a note**. If you must overlap (dataset size limitation), make it explicit and discuss the implications.

> [!NOTE]
> **t-SNE is stochastic**: Always set a random seed and run with at least 2 perplexity values. Never present a single t-SNE plot without mentioning the perplexity.

> [!TIP]
> **Cosine annealing LR schedule** significantly improves SimCLR/MoCo convergence on small datasets. Add it.
