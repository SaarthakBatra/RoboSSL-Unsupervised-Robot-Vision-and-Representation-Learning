# Finetune Module

> Runs downstream evaluation protocols.

---

## 1. What This Module Does
Evaluates learned representations (BYOL, MoCoV2, SimCLR) and a random baseline (Scratch) on downstream tasks (Motion, Depth, Exposure) using two protocols:
1. **Linear Probing**: Frozen backbone + single linear layer.
2. **Full Finetuning**: Full backprop on both backbone and head.

The final output is a completed `logs/results_table.csv` Matrix comparing SSL vs. baseline.

---

## 2. Setup & Execution
Run individual isolated evaluation scripts for each method. 
For Phase 3a Optuna hyperparameter sweeps:
```bash
python -m scripts.evaluate_byol
python -m scripts.evaluate_mocov2
python -m scripts.evaluate_simclr
python -m scripts.train_scratch
```

---

## 3. Configuration Parameters
*TBD.*

---

## 4. Example Outputs
*TBD.*

---

## 5. Developer Retrospective

**First Approach (Phase 3):**
Initially, we relied on static heuristic hyperparameters (e.g., hardcoded epochs, fixed learning rates across all tasks). While Depth and Exposure solved easily, Motion evaluations yielded heavily variant results. Notably, SimCLR linear and finetune accuracies were trailing the Scratch baseline, contrary to SSL expectations.

**The Realization (Shift to Phase 3a):**
We realized that Self-Supervised models are extremely sensitive to downstream hyperparameters (especially learning rate and weight decay). Static heuristics were under-representing the true capabilities of the SSL encoders. We halted the phase and injected **Phase 3a (Optuna Hyperparameter Tuning)**.

**Final Tuning Results (Phase 3a):**
By orchestrating an automated Optuna search (20 trials per task/protocol) with a `MedianPruner`, we correctly optimized the models. 
- **Exposure** was trivial (100% across the board).
- **Depth** benefited greatly from SSL (Linear SSL probe ~98.7% vs Scratch 85.3%).
- **Motion**, the hardest task, showed the true winner. After tuning, BYOL reached 63.3% accuracy, outperforming the tuned Scratch baseline (60.0%), SimCLR (60.0%), and MoCoV2 (58.0%). BYOL was confirmed as the most robust encoder for motion-relevant features.

**ViT-Tiny Ablation (Phase 3b):**
We ran an ablation study replacing the ResNet-18 with a ViT-Tiny backbone. Since ViTs lack CNN inductive biases and easily overfit on 500 frames, we employed advanced regularization (Optuna-tuned Layer-wise LR Decay, heavy dropout, and label smoothing).
- **Exposure/Depth:** Performed strongly (100% and 94%), confirming that spatial and brightness features are easily captured by ViT patch embeddings.
- **Motion:** Performance collapsed compared to ResNet-18. The best ViT method (BYOL) reached only 44.7% accuracy, while SimCLR and MoCoV2 failed to beat the Scratch baseline (34.0%).
- **Conclusion:** ResNet-18 remains our primary backbone due to its superior data-efficiency on small datasets, while BYOL is confirmed as the most robust SSL method across architectures.
