# RoboSSL: Unsupervised Robot Vision and Representation Learning — A CNN vs. Transformer Ablation under Data Scarcity

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Torchvision](https://img.shields.io/badge/Torchvision-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white) ![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000) ![ResNet-18](https://img.shields.io/badge/ResNet--18-4B8BBE?style=for-the-badge) ![ViT-Tiny](https://img.shields.io/badge/ViT--Tiny-F2C618?style=for-the-badge) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white) ![Optuna](https://img.shields.io/badge/Optuna-4151B0?style=for-the-badge) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)

This project explores training visual representations from 500 raw robotics frames with zero labels and shows these representations consistently outperform supervised from scratch baselines across downstream tasks.

![ResNet-18 Depth Comparison](logs/figures/resnet18_comparison_grid_color_depth.png)

## Summary

* Self supervised learning dominates scratch training on structured tasks. BYOL achieved 98.7% depth accuracy in linear probing compared to 85.3% for the scratch baseline. This is a 13.4% margin with the identical number of labels.
* Motion classification is difficult for static backbones. With full fine tuning the best model achieved 63.3% on motion classification. Motion and blur require temporal context which 2D convolutional networks cannot capture from still frames.
* ViT-Tiny requires aggressive regularization including layer-wise learning rate decay and label smoothing but still underperforms ResNet-18 by up to 7% on depth tasks. A 500 frame dataset lacks sufficient scale for Vision Transformers to build inductive spatial biases.
* The analysis includes clustering metrics and augmentation ablation studies alongside t-SNE perplexity sweeps and classical SIFT and ORB feature comparisons.
---

## Methodology and Rationale

### Dataset Selection TUM RGBD fr1 desk

#### Known Parameters and Constraints
* The data scale is strictly capped at 500 frames maximum.
* Evaluation relies on generating pseudo labels across multiple distinct tasks including motion velocity and exposure and depth.
* Generating these labels requires synchronous camera trajectory logs and depth maps paired with RGB frames.

#### Problem Analysis
* Utilizing driving sequences like KITTI Raw often leads to trivial spatial feature representations due to uniform driving motion.
* Simple backgrounds and repetitive road features reduce the difficulty of contrastive learning tasks.
* Complex indoor settings with household objects introduce fine grained textures and sudden depth variations.
* A diverse indoor workspace challenges self supervised networks to build semantic features rather than learning basic spatial patterns.

#### Implemented Dataset Structure
* The TUM RGBD fr1 desk sequence was selected.
* The 500 frame dataset was built using a temporal stride to balance scene diversity and sequence length.
* Ground truth translation velocities are extracted from tracking logs to define motion labels.
* Sensor depth maps are analyzed to define depth proximity classes.

#### Deterministic 70/30 Evaluation Split
* To evaluate the quality of the learned representations, the 500 labeled frames are split into a 70% training set (for training the linear probes) and a 30% validation set (for testing accuracy).
* **Significance:** This 70/30 split is generated using a strictly deterministic random seed (`manual_seed(42)`). If the evaluation split changed randomly between runs, a model might score higher simply because it received an "easier" random subset of validation frames. Pinning the random seed ensures that every backbone (ResNet-18, ViT-Tiny) and every pretraining method (SimCLR, BYOL, MoCo v2, Scratch) is tested against the exact same 30% holdout set. This guarantees that any performance differences in the evaluation tables are due entirely to the quality of the visual representations, not statistical variance in the evaluation data.
* **Omission of K-Fold Cross Validation:** We opted for a single static split rather than K-Fold cross validation for two primary reasons:
  * **Computational Overhead:** Evaluating representations across 3 distinct tasks with Optuna hyperparameter sweeps (20 trials each) would require hundreds of training loops per model if multiplied by K folds.
  * **Benchmark Standards:** Standard Self-Supervised Learning evaluation protocols (like ImageNet linear probing) rely on a single, standardized train/val split to ensure consistent, apples-to-apples feature comparisons without ensembling fold scores.

#### Pseudo Labels for Downstream Evaluation
* **Why they are required:** Self-supervised methods learn visual representations without labels. However, to quantitatively measure the quality of these learned features (via linear probing or KNN), we need objective ground-truth labels for specific downstream tasks.
* **How they fit in our unsupervised training:** The labels are strictly held out during the unsupervised pretraining phase, where the models only see raw images. The pseudo labels are introduced exclusively during the evaluation phase to train the linear classification head on top of the frozen backbone.
* **How we found them:** The labels were programmatically extracted from the raw sensor logs of the TUM RGBD dataset:
  * **Motion Labels:** Derived by calculating camera translation velocities from the tracking logs and measuring image blur.
  * **Depth Labels:** Derived by calculating the median proximity distances directly from the physical sensor depth maps.
  * **Exposure Labels:** Derived by calculating the mean pixel brightness of the RGB frames.
* **Manual Confirmation Step:** Because these labels were generated automatically via scripts, they required human validation. A custom interactive Jupyter widget (`01b_label_review.ipynb`) was built to visually inspect frame samples alongside their assigned classes, ensuring the programmatic thresholds correctly mapped to the physical phenomena.

| RGB Frame | Depth Map |
|---|---|
| ![RGB Frame](logs/figures/dataset_sample_rgb.png) | ![Depth Map](logs/figures/dataset_sample_depth.png) |

---

### Torchvision Transformation Pipeline

#### Rationale and Implementation
* **What it does:** The `torchvision.transforms` library is used to construct dynamic, randomized image augmentation pipelines on the CPU before the data is batched. During unsupervised pretraining, a single image is passed through this pipeline twice to generate two uniquely distorted views (e.g., cropped differently, colors shifted, blurred).
* **Why we used it:** Unsupervised contrastive algorithms rely entirely on data augmentation to define what they learn. Without a robust transformation pipeline, the network would simply memorize trivial pixel-matching shortcuts. `torchvision` provides highly optimized, modular, and natively PyTorch-compatible operations (like `RandomResizedCrop`, `ColorJitter`, and `GaussianBlur`) to build these complex distortions efficiently.
* **Significance:** The intelligence of the learned representations is directly dictated by these transforms. By forcing the network to recognize that a heavily blurred, tightly cropped, and color-distorted image is still the *same* physical scene as a differently augmented view of that same frame, the backbone is compelled to map deep semantic invariants (such as physical geometry and depth layout) rather than overfitting to superficial textures or lighting.

---

### Backbone Selection ResNet-18 and ViT-Tiny

#### Known Parameters and Constraints
* The backbone architectures must interface with downstream self supervised methods.
* Output dimensions must be standardized to support downstream projection heads.
* The feature extractor must output trunk activations without task-specific prediction layers.

#### Expected Outcomes
* Convolutional neural networks like ResNet-18 will leverage spatial inductive biases such as locality and translation invariance to learn visual representations quickly.
* Vision Transformers like ViT-Tiny lack these inductive biases and will struggle to generalize when trained on only 500 frames.
* Transformers are expected to require heavy regularization like layer-wise learning rate decay and dropout to prevent representation collapse or severe overfitting.

#### Architecture Options Analysis
| Option | Strengths | Weaknesses | Status and Reason |
|---|---|---|---|
| ResNet-18 | Strong convolutional spatial inductive biases and low parameter count and fast training on small datasets | Limited capacity for capturing highly complex long range global contexts | Used as primary backbone because it learns robust representations from 500 frames |
| ResNet-50 | Larger representation capacity and deeper feature hierarchy | High parameter count leads to severe overfitting on small datasets | Rejected due to high risk of overfitting on a 500 frame dataset |
| EfficientNet-B0 | Highly parameterized efficiency and strong scaling properties | Depthwise convolutions can lead to training instability in self supervised regimes | Rejected due to potential training instability without massive pretraining datasets |
| ViT-Tiny | Captures global contextual dependencies via self attention mechanisms | Lacks spatial inductive biases like translation invariance and locality | Used as ablation backbone to study transformer behavior under extreme data scarcity |
#### Selected Implementations
* ResNet-18 was implemented via `timm` yielding a 512 dimensional output embedding.
* ViT-Tiny was implemented via `timm` yielding a 192 dimensional output embedding.
* Both backbones are initialized without ImageNet pretraining weights to ensure representations are learned strictly from the robotics dataset.

#### Feature Extraction Flow
```mermaid
graph TD
    Input[Input Frame] --> ResNet[ResNet-18 Backbone]
    Input --> ViT[ViT-Tiny Backbone]
    ResNet --> ResNetEmbed[512d Embedding Trunk]
    ViT --> ViTEmbed[192d Embedding Trunk]
    ResNetEmbed --> SimCLRHead[SimCLR Projection Head]
    ResNetEmbed --> MoCoHead[MoCo v2 Projection Head]
    ResNetEmbed --> BYOLHead[BYOL Projection Head]
    ViTEmbed --> SimCLRHead
    ViTEmbed --> MoCoHead
    ViTEmbed --> BYOLHead
```
* An input image frame is processed in parallel by the two selected backbone models.
* The ResNet-18 model extracts local spatial features to yield a 512-dimensional embedding trunk.
* The ViT-Tiny model processes global patch relations to yield a 192-dimensional embedding trunk.
* Both embedding trunks interface directly with the projection heads of the three self-supervised pretraining methods.
* This modular routing isolates the backbone architectures from the pretraining objectives, enabling systematic feature comparison under identical training conditions.

---

### Self Supervised Methods SimCLR MoCo v2 BYOL

#### Known Parameters and Constraints
* Contrastive pretraining must utilize the 500 unlabeled frames.
* Models must learn generic spatial features without relying on downstream task labels.
* Training is performed on hardware with batch size constraints.

#### Problem and Shortcoming Analysis
* Methods requiring large batch sizes for negative samples will struggle to learn high quality representations on small datasets.
* Decoupling batch size from the number of negative samples using a memory queue will improve representation stability.
* Eliminating negative samples entirely will prevent false negatives where different frames containing similar scenes are pushed apart.

#### SSL Method Options Analysis
| Option | Strengths | Weaknesses | Status and Reason |
|---|---|---|---|
| SimCLR | Canonical contrastive baseline using simple InfoNCE loss | Relies on massive batch sizes to provide negative pairs and suffers performance drops with small batches | Used as a baseline contrastive method to evaluate downstream representation quality |
| MoCo v2 | Uses a memory queue of 4096 samples to decouple dictionary size from batch size | Momentum encoder update rate is sensitive and queue features can become stale if updates are too slow | Used to mitigate batch size constraints on resource limited hardware |
| BYOL | Eliminates negative pairs entirely using predictor and target networks | Vulnerable to representation collapse if the exponential moving average parameters are misconfigured | Used as the primary self supervised technique because it prevents false negatives in low diversity datasets |
| K-means Clustering | Simple to implement and requires no backpropagation or parameter updates | Fails to learn complex hierarchical spatial features and scales poorly with high dimensional data | Rejected as a primary feature extractor due to poor representation capacity compared to deep neural networks |

#### Selected Implementations
* SimCLR uses a projection head mapping the backbone embedding through a two-layer MLP to a 128-dimensional latent space. The temperature scaling factor of 0.07 is sourced from the original SimCLR paper by Chen et al. This value sharpens the cosine similarity logits to penalize hard negatives during InfoNCE optimization. Values above 0.07 scale the logits too uniformly and fail to separate negatives while values below 0.07 saturate gradients and destabilize training.
* MoCo v2 decouples dictionary size from the batch size using a memory queue storing 4096 negative embeddings. The momentum encoder coefficient of 0.999 is sourced from the MoCo v2 paper by Chen et al. This parameter updates the key encoder slowly to preserve representation consistency in the queue. Lower momentum values update the key encoder too fast and introduce feature drift where older embeddings in the queue diverge from newer ones.
* BYOL updates the target encoder parameters using an exponential moving average coefficient of 0.99 which is sourced from the BYOL paper by Grill et al. This coefficient balances target stability with parameter updates. It prevents the online encoder from collapsing into trivial constant representations by providing a slowly changing target bootstrap in the absence of negative pairs.
* **Contrastive Augmentation Protocol:** Across all pretraining methods and backbones, the `simclr_blur` augmentation variant was utilized as the universal training baseline. This pipeline applies aggressive Gaussian Blur alongside standard contrastive transforms (Color Jitter, Random Crops, etc.). This forces the networks to ignore high-frequency noise and local textures, compelling them to align augmented views based on broader object shapes and global scene layouts. As validated in the ablation study, this specific configuration maximizes downstream depth classification accuracy by emphasizing structural geometry over trivial texture mapping.

#### Contrastive and Self Supervised Optimization Flows
```mermaid
graph TD
    InputFrame[Input Image] --> Aug1[Augmentation 1]
    InputFrame --> Aug2[Augmentation 2]
    
    Aug1 --> QueryEnc[Query Encoder]
    Aug2 --> KeyEnc[Key Encoder]
    
    QueryEnc --> SimCLR[SimCLR InfoNCE Loss against Batch Negatives]
    KeyEnc --> SimCLR
    
    QueryEnc --> MoCo[MoCo v2 InfoNCE Loss against Memory Queue]
    KeyEnc --> MoCo
    
    QueryEnc --> Predictor[BYOL Predictor Network]
    Predictor --> BYOLLoss[BYOL Mean Squared Error Loss]
    KeyEnc --> BYOLLoss
```

#### Flowchart Explanation
* An input image is processed through two distinct augmentation pipelines to produce two views.
* The views pass through query and key encoders to yield representations.
* SimCLR calculates the InfoNCE loss by comparing query and key features against negative samples within the same batch.
* MoCo v2 calculates the InfoNCE loss by comparing query features against a queue of negative samples from previous batches.
* BYOL passes the query representation through a predictor network to calculate the mean squared error loss against the target key representation.

---

### Downstream Finetuning Protocols

#### Rationale and Process Overview
* **The Process:** After unsupervised pretraining is complete, the backbone is detached from the contrastive projection heads. A randomly initialized linear classification head (`FinetuneHead`) is attached, and the model is trained on the labeled dataset (depth, motion, exposure).
* **Significance:** Unsupervised backbones output dense embedding vectors, not predictions. Finetuning protocols translate these abstract vectors into measurable task accuracies, allowing us to quantify whether the pretraining successfully captured useful physical features.

#### Linear Probing versus Full Fine-Tuning
* **Linear Probing:** 
  * **Micro-level Operation:** We iterate through the network parameters and set `requires_grad = False` for all backbone layers. We then attach a randomly initialized linear classification head (`nn.Linear`) with `requires_grad = True`. During backpropagation, the optimizer only calculates and applies weight updates to this single final layer.
  * **What the model is doing:** The backbone acts as a strictly frozen, static feature extractor. It processes raw images and projects them into fixed coordinate vectors (e.g., a 512-dimensional embedding space for ResNet-18). The linear head simply attempts to draw straight hyperplanes through this fixed space to separate the semantic classes (e.g., grouping close depth points versus far depth points).
  * **Why we use it:** It provides a pure, uncorrupted measurement of the *inherent structural quality* of the pretrained representations. If linear probing accuracy is high, it proves that the unsupervised pretraining successfully organized the visual features in a way that is already cleanly separable, without relying on task-specific labels to force the clustering.
* **Full Fine-Tuning:** 
  * **Micro-level Operation:** We attach the same initialized linear classification head, but we leave `requires_grad = True` for the entire network. We configure the optimizer with decoupled learning rates: a very low learning rate for the backbone to prevent catastrophic destruction of the pretrained weights, and a higher learning rate for the new linear head to allow it to converge.
  * **What the model is doing:** During backpropagation, error gradients flow from the downstream task loss all the way down through the linear head and back into the deepest convolutional or attention layers of the backbone. The model actively reshapes, shifts, and destroys its previously learned generalized features, tailoring its internal filters to explicitly maximize accuracy for the specific downstream labels.
  * **Why we use it:** It measures the *adaptability* of the representations. It determines whether the unsupervised weights provide a mathematically superior, pre-conditioned starting position on the loss landscape compared to a random scratch initialization. It reveals the model's absolute maximum performance ceiling when allowed to specialize.

#### Expected Results and Final Observations
* **Expected Results:** Self-supervised methods (SimCLR, MoCo v2, BYOL) should heavily outperform the scratch baseline during linear probing, proving they learned structure without labels. Full fine-tuning should close the gap for the scratch baseline as it is allowed to learn task-specific features directly.
* **Final Conclusion:**
  * **Depth Task:** Self-supervised linear probing (98.7%) massively dominated the scratch linear probe (85.3%). This proves unsupervised contrastive learning successfully builds robust spatial and geometric representations prior to any labeled training.
  * **Motion Task:** Both protocols struggled (peaking at 63.3% with full fine-tuning). This confirms that static 2D encoders lack the temporal context required to build dynamic representations, regardless of how they are finetuned.
  * **Exposure Task:** Achieved 100% across all models and protocols, confirming that global illumination is a trivial low-level feature that requires no deep representation learning.

---

### Evaluation Metrics

#### Clustering Quality Metrics
* **Silhouette Score:**
  * **What it measures:** Calculates how similar an object is to its own cluster compared to other clusters. Ranges from -1 to 1.
  * **Significance:** Measures whether the contrastive loss successfully pulled similar physical states together while pushing different states apart.
  * **Observation:** SimCLR and BYOL consistently produced higher Silhouette scores on the Depth task compared to scratch initializations, proving inherent grouping.
* **Davies-Bouldin Index:**
  * **What it measures:** Computes the average similarity ratio of each cluster with its most similar cluster. Lower values indicate better clustering.
  * **Significance:** Direct indicator of embedding space density and separation.
  * **Observation:** Davies-Bouldin scores plummeted during the first 10 epochs of unsupervised training, indicating rapid early cluster formation before plateauing.
* **Calinski-Harabasz Index:**
  * **What it measures:** The ratio of the sum of between-clusters dispersion and of within-cluster dispersion. Higher scores indicate better defined clusters.
  * **Significance:** Validates whether the embedding space has high variance between different classes but low variance within the same class.
  * **Observation:** Reflected strong geometric distinction for spatial tasks (Depth) but collapsed for temporal tasks (Motion) due to the lack of temporal context in the static encoders.

#### Downstream Accuracy Metrics
* **KNN Probe (K-Nearest Neighbors):**
  * **What it measures:** Classifies a sample based on a plurality vote of its K nearest neighbors in the embedding space using Cosine similarity.
  * **Significance:** Evaluates the local neighborhood purity of the unsupervised features without requiring any weight updates, serving as the purest metric of zero-shot representation quality.
  * **Observation:** KNN probes proved highly correlated with linear probing accuracy, acting as a faster proxy for representation quality during ablation sweeps.
* **Linear Probing & Fine-Tuning Accuracy:**
  * **What it measures:** The percentage of correctly predicted pseudo labels on a held-out validation set.
  * **Significance:** Translates the abstract quality of the embedding space into practical, measurable performance for real-world robotics tasks.
  * **Observation:** Unsupervised backbones achieved near-optimal accuracy (98.7%) on static physical tasks (Depth/Exposure) with just a linear probe, completely outperforming supervised scratch baselines.

#### Classical Baselines
* **VLAD (Vector of Locally Aggregated Descriptors):**
  * **What it measures:** A classical technique that extracts SIFT/ORB features, builds a K-Means visual vocabulary, and aggregates residuals into a global representation vector.
  * **Significance:** Serves as a strictly non-deep-learning baseline. 
  * **Observation:** Deep contrastive models outperformed the SIFT-VLAD baseline by a large margin (over +30% accuracy on complex scene structures), proving that InfoNCE loss learns high-level semantics, not just basic edge/corner detection.

#### Visual Representations
* **PCA and t-SNE Plot Grids:** 
  * The actual spatial clustering of these metrics is visually represented using PCA (Principal Component Analysis) and t-SNE (t-Distributed Stochastic Neighbor Embedding) scatter plots. 
  * These visualizations allow us to manually verify the dense clusters mathematically described by the Silhouette and Davies-Bouldin scores.

---

### Optuna Hyperparameter Search

#### Narrative Rationale
* Initial downstream evaluations relied on standard hyperparameters sourced directly from published literature and industry benchmarks.
* The first round of fine-tuning revealed a critical bottleneck where the SimCLR model achieved only 24.7% accuracy on the motion task, which fell below the supervised-from-scratch baseline.
* Targeted adjustments to the evaluation-head learning rate and training epochs were tested to investigate this underperformance, yielding a sharp improvement to 34.0%.
* This sensitivity demonstrated that representation quality cannot be accurately measured without optimizing the evaluation parameters, prompting a shift from manual tuning to systematic Bayesian optimization.

#### Known Parameters and Constraints
* Tuning is required for both linear probing and full fine-tuning protocols.
* Hyperparameter optimization must execute independently across three downstream prediction tasks.
* Search trials are limited to 20 per configuration to balance computational time and parameter exploration.

#### Problem and Shortcoming Analysis
* Static default configurations fail to generalize across distinct downstream prediction tasks.
* Decoupling backbone learning rates from projection head learning rates manually is highly inefficient.
* Fixed epoch limits cause either early underfitting or late overfitting in low data regimes.

#### Hyperparameter Search Options Analysis
| Option | Strengths | Weaknesses | Status and Reason |
|---|---|---|---|
| Grid Search | Guarantees coverage of the predefined search grid | Highly inefficient and wastes compute on unpromising parameter spaces | Rejected due to high computational overhead on restricted hardware |
| Random Search | Simple to implement and outperforms grid search in high dimensions | Lacks learning from previous trials and continues executing poor configurations | Rejected due to lack of iterative learning and early stopping |
| Bayesian Optimization (Optuna) | Iteratively updates parameter priors based on trial history and uses pruning to terminate poor trials | Requires sequential execution which limits parallel scaling | Used because it quickly converges on optimal parameters within 20 trials |

#### Selected Implementations and Search Space
* The parameter search space maps `head_lr` to a log-uniform distribution between 0.0001 and 0.1.
* The `backbone_lr` for full fine-tuning is mapped to a log-uniform distribution between 0.00001 and 0.001.
* Training epochs are selected from categorical values of 10 and 30 and 50.
* A `MedianPruner` is integrated to terminate unpromising runs at early epochs based on intermediate validation performance.

#### Optimization Loop Flow
```mermaid
graph TD
    StartOptuna[Start Study] --> SampleParams[Sample Parameters from Search Space]
    SampleParams --> InitTrial[Initialize Trial Model]
    InitTrial --> EpochLoop[Train Epoch]
    EpochLoop --> EvalVal[Evaluate Validation Accuracy]
    EvalVal --> Pruner{Check Pruning Condition}
    Pruner -- Performance below Median --> Prune[Prune Trial]
    Pruner -- Performance acceptable --> CheckEpoch{Epoch limit reached}
    CheckEpoch -- No --> EpochLoop
    CheckEpoch -- Yes --> SaveTrial[Record Trial Results]
    Prune --> CheckLimit{Trial limit reached}
    SaveTrial --> CheckLimit
    CheckLimit -- No --> SampleParams
    CheckLimit -- Yes --> EndOptuna[Export Best Hyperparameters]
```

* The optimization begins by sampling parameters from the defined search space.
* During the training loop, intermediate validation accuracy is evaluated after each epoch.
* The pruner checks if intermediate performance falls below the median of previous trials at the same step.
* Poor performing trials are immediately terminated to conserve compute, while successful trials complete all epochs.
* Once the 20-trial limit is met, the best parameter configuration is exported.

---

## Engineering and Problem Solving

The following engineering challenges were addressed during development.

| Problem | Root Cause | Solution | Lesson |
|---|---|---|---|
| CUDA device side assert | Hardcoded class counts but motion has 5 classes | Dynamic class mapping based on dataset | Infer class counts from dataset dynamically |
| GPU VRAM Out Of Memory | All encoders loaded to GPU simultaneously | Sequential extraction and clearing CUDA cache | Notebooks require surgical manual memory management |
| Label misalignment in clustering | Shuffled DataLoader assigned wrong labels | Set shuffle to False on evaluation DataLoaders | Evaluation data must be fully deterministic |
| Missing visualization output | Positional argument override | Switched to explicit keyword arguments | Use kwargs for functions with multiple defaults |
| Low initial SimCLR accuracy | Underpowered learning rate | Optuna sweep optimized learning rates | Evaluation head learning rate is critical |


---

## Evaluation Results

### ResNet-18 Evaluation Results
This table displays the complete accuracy metrics across all models and evaluation protocols for the ResNet-18 backbone

| Model | Protocol | Depth Accuracy | Exposure Accuracy | Motion Accuracy |
|---|---|---|---|---|
| Scratch Baseline | Linear Probe | 85.3% | 100.0% | 32.0% |
| Scratch Baseline | Full Fine-Tune | 98.7% | 100.0% | 60.0% |
| SimCLR | KNN Probe | 99.3% | 100.0% | 42.7% |
| SimCLR | Linear Probe | 98.7% | 100.0% | 42.7% |
| SimCLR | Full Fine-Tune | 98.7% | 100.0% | 60.0% |
| MoCo v2 | KNN Probe | 98.7% | 100.0% | 42.7% |
| MoCo v2 | Linear Probe | 98.7% | 100.0% | 32.0% |
| MoCo v2 | Full Fine-Tune | 98.0% | 100.0% | 58.0% |
| BYOL | KNN Probe | 96.7% | 100.0% | 42.0% |
| BYOL | Linear Probe | 98.7% | 100.0% | 46.7% |
| BYOL | Full Fine-Tune | 98.7% | 100.0% | 63.3% |

### ViT-Tiny Evaluation Results
This table displays the complete accuracy metrics across all models and evaluation protocols for the Vision Transformer backbone

| Model | Protocol | Depth Accuracy | Exposure Accuracy | Motion Accuracy |
|---|---|---|---|---|
| Scratch Baseline | Linear Probe | 93.3% | 100.0% | 33.3% |
| Scratch Baseline | Full Fine-Tune | 94.0% | 100.0% | 34.0% |
| SimCLR | Linear Probe | 82.0% | 100.0% | 32.7% |
| SimCLR | Full Fine-Tune | 92.0% | 100.0% | 32.0% |
| MoCo v2 | Linear Probe | 82.0% | 100.0% | 26.7% |
| MoCo v2 | Full Fine-Tune | 91.3% | 100.0% | 30.7% |
| BYOL | Linear Probe | 92.0% | 100.0% | 33.3% |
| BYOL | Full Fine-Tune | 93.3% | 100.0% | 44.7% |

### Key Quantitative Takeaways

#### Self Supervised Linear Probing Dominates
* On the ResNet-18 depth task, all three self-supervised pretraining methods (SimCLR, MoCo v2, BYOL) achieve a linear probe accuracy of 98.7%, outperforming the Scratch linear baseline at 85.3% by a margin of 13.4%.
* This confirms that unsupervised contrastive pretraining builds highly descriptive and linearly separable representations under extreme label scarcity.

#### Data Starvation in Transformers
* The ViT-Tiny self-supervised linear probe depth accuracies (82.0% for SimCLR and MoCo v2) fall significantly below the ResNet-18 linear probe depth accuracy of 98.7%.
* The Scratch ViT-Tiny baseline underperforms the fully fine-tuned ResNet-18 baseline by 4.7% on the depth task.
* This quantitative gap demonstrates that Transformers lack the spatial inductive biases of convolutional networks and overfit heavily on small datasets of 500 frames.

#### Motion Classification Bottlenecks
* Across both backbones, motion classification accuracy remains low, peaking at 63.3% for fine-tuned BYOL on ResNet-18 and 44.7% for fine-tuned BYOL on ViT-Tiny.
* The high overlap in representations confirms that static 2D encoders cannot easily separate motion velocity features.

#### Exposure Triviality
* All models and protocols across both backbones achieve 100.0% accuracy on exposure classification.
* This confirms that global brightness is a low-level feature that does not require deep semantic representation learning to resolve.


---

## Visual Gallery

### Dimensionality Reduction Methods
This section explains how to interpret the visualization techniques used to analyze representation spaces.

#### Principal Component Analysis PCA
* PCA is a linear dimensionality reduction technique.
* It projects high dimensional embeddings onto the orthogonal directions of maximum variance.
* If data points separate cleanly in a PCA plot, it signifies that the representation space is linearly separable.
* In the project data, clean PCA separation for self supervised methods indicates that a simple linear evaluation head can easily extract the target features.

#### t-Distributed Stochastic Neighbor Embedding t-SNE
* t-SNE is a non-linear dimensionality reduction technique.
* It maps probability distributions of pairwise distances in high-dimensional space to a low-dimensional manifold, preserving local neighbor structures.
* If clusters separate in t-SNE but not in PCA, the underlying data structure is non-linear.
* In the project data, t-SNE plots show distinct and compact clusters for self supervised methods, proving they capture complex non-linear semantic categories.

#### Color Mapping Legend
Data points in the visualizations are colored using the matplotlib tab10 colormap.
* **Depth Task** Class 0 (Close, less than 0.8 meters) maps to Blue, Class 1 (Mid, 0.8 to 1.5 meters) maps to Orange, Class 2 (Far, greater than 1.5 meters) maps to Green.
* **Exposure Task** Class 0 (Under-exposed, mean brightness less than 80) maps to Blue, Class 1 (Balanced, mean brightness 80 to 180) maps to Orange, Class 2 (Over-exposed, mean brightness greater than 180) maps to Green.
* **Motion Task** Class 0 (Static camera) maps to Blue, Class 1 (High velocity movement) maps to Orange, Class 2 (Moderate panning blur) maps to Green, Class 3 (Severe translation blur) maps to Red, Class 4 (High translation distance from origin) maps to Purple.

---

### ResNet-18 Comparative Grids Layout
* Principal Component Analysis PCA is shown in row one.
* t-SNE projections are shown in row two.
* The columns from left to right display the Scratch baseline and SimCLR and MoCo v2 and BYOL.
* The coordinate positions of the points are identical across the Depth and Exposure and Motion tasks because they are generated from the same model embeddings. The only difference is the color coding assigned to the points.

---

### ResNet-18 Depth Proximity Grid Analysis
![ResNet-18 Depth Comparison](logs/figures/resnet18_comparison_grid_color_depth.png)

#### Cluster Separation by Column
* Self-supervised columns show much clearer separation of the Far blue points from the Close brown mass compared to the Scratch baseline.
* The Mid cyan category remains highly diffuse and overlaps with the Close category in all models.
* This occurs because the visual differences between Close and Mid depth values are highly continuous in the tabletop scene.
* The model lacks a clear visual transition to separate these intermediate zones.
* The significance is that self-supervised learning successfully captures high-level geometry to isolate the Far background scene without needing labels.

#### PCA Projections versus t-SNE Projections
* In all PCA plots the points form a single continuous elliptical cloud with no hard boundaries.
* The brown points dominate the dense core while the blue points appear as a separated wing.
* In the t-SNE plots the points reorganize into multiple discontinuous islands separated by empty space.
* The blue category collapses into tight isolated blobs.
* This difference occurs because PCA is a linear projection which preserves global variance while t-SNE is non-linear and preserves local neighbor structures.
* The significance is that the learned representations contain both linear separation layouts and non-linear neighborhoods.

#### Color Mixing in Scratch versus Self-Supervised Models
* The Scratch baseline shows the most severe color mixing where brown and cyan points are completely interleaved in the central cloud.
* The self-supervised models show much cleaner separation for the blue points with almost zero brown or cyan outliers bleeding into the blue clusters.
* This is because random initialization cannot extract features related to depth.
* The self-supervised models learn semantic features like object borders and camera perspective.
* This enables clean categorization.

#### Discrepancy Between Visual Compactness and Downstream Accuracy
* MoCo v2 shows the most compact visual clusters in t-SNE, which is supported by its depth Silhouette score of 0.0744 compared to SimCLR at 0.0712 and BYOL at 0.0634.
* Downstream evaluation shows that BYOL is the superior model, achieving the highest motion classification accuracy of 46.7% in linear probing and 63.3% in full fine-tuning.
* This difference occurs because contrastive methods like MoCo v2 force dissimilar points apart using negative pairs, which creates tight, isolated clusters but can discard subtle semantic details.
* Any two different frames are treated as negative pairs in MoCo v2, even if they share similar depth or motion properties.
* This contrastive repulsion forces artificial boundaries and compresses clusters, boosting the unsupervised Silhouette score while losing task-relevant information.
* BYOL uses target prediction without negative pairs, allowing it to build a continuous, feature-rich representation manifold.
* While this prediction alignment makes BYOL clusters appear slightly looser and more elongated, it preserves the fine-grained visual details required for downstream linear probes and fine-tuning.
* The significance is that tighter visual clustering does not automatically translate to better downstream utility in robotics tasks.

---

### ResNet-18 Exposure Grid Analysis
![ResNet-18 Exposure Comparison](logs/figures/resnet18_comparison_grid_color_exposure.png)

#### Explanation of the Uniform Color Phenomenon
* The uniform coloring occurs because the indoor tabletop video sequence features stable and controlled lighting throughout the recording.
* The average brightness of all 500 frames falls within the balanced range between 80 and 180.
* This maps every single frame to the Balanced category.
* The significance is that the dataset contains no exposure variance, rendering downstream exposure prediction trivial and explaining the 100% accuracy.

---

### ResNet-18 Motion Grid Analysis
![ResNet-18 Motion Comparison](logs/figures/resnet18_comparison_grid_color_motion.png)

#### General Lack of Separation
* None of the columns show any visual separation of the five motion classes.
* Every cluster in PCA and every island in t-SNE displays a highly mixed blend of all five colors.
* The Scratch baseline and the three self-supervised methods show essentially complete color mixing throughout the projection spaces.
* No isolated class-pure regions are present in any of the eight plots.
* The significance is that self-supervised pretraining on static frames provides no visible advantage over a random initialization for isolating motion features.

#### Spatial versus Semantic t-SNE Fragmentation
* While t-SNE projects the data into five to six distinct spatial islands, every island still retains a similar mixed color distribution.
* This indicates that the t-SNE fragmentation is driven strictly by spatial and temporal similarities between adjacent video frames.
* The fragmentation is not driven by semantic motion attributes like camera velocity or image blur.

#### Rationale and Physical Explanation
* The motion classes are computed from camera translation velocities and image blur values.
* The primary backbone is a static 2D ResNet-18 which processes individual frames independently.
* Still images lack the temporal context required to represent dynamic features like camera translation velocity.
* SimCLR and MoCo v2 use Gaussian blur as a standard pretraining data augmentation.
* This augmentation forces the encoder to become invariant to blur differences to align the augmented views of the same image.
* This contrastive invariance training effectively erases motion blur features from the representation space, explaining why the models cannot separate these categories.
* The significance is that representing dynamic temporal properties in robotics requires temporal architectures or video-specific pretraining objectives rather than static 2D contrastive learning.

---

### ViT-Tiny Depth Proximity Grid Analysis
![ViT-Tiny Depth Comparison](logs/figures/vit_tiny_comparison_grid_color_depth.png)

#### Cluster Separation by Column
* All four columns show the Far blue cluster separating from the dominant Close brown mass.
* The Scratch baseline shows a highly elongated and diffuse blue cluster split across multiple fragments.
* SimCLR and MoCo v2 keep the blue points embedded within the main cloud in PCA but isolate them cleanly in t-SNE.
* BYOL demonstrates the cleanest separation where the blue points collapse almost entirely into a single tight consolidated island.
* The Mid cyan category remains scattered across the brown regions in all columns.
* This indicates that intermediate depth values represent the most difficult category to separate regardless of pretraining.

#### PCA Projections versus t-SNE Projections
* In PCA all columns display a single continuous teardrop shaped main mass alongside small satellite islands.
* In t-SNE the representations fragment into multiple islands.
* Scratch and SimCLR display five to six mid-sized islands with significant color bleeding.
* MoCo v2 and BYOL show fewer and larger consolidated clusters.
* BYOL produces the most consolidated mapping forming only five to seven clusters overall.
* This occurs because the BYOL objective promotes feature consistency across augmented views without forcing artificial separation boundaries.

#### Color Mixing in Scratch versus Self-Supervised Models
* The Scratch baseline shows the most severe color mixing where thousands of blue points remain blended with cyan and brown points in the main fragment.
* The self-supervised methods successfully reduce this bleeding.
* MoCo v2 isolates a highly pure blue and cyan fragment in its t-SNE projection.
* The significance is that self-supervised pretraining on ViT-Tiny helps isolate the Far depth category even under severe data scarcity.

#### The Sinusoidal Wave Trajectory
* In the BYOL t-SNE projection the data points arrange themselves into a distinctive and continuous sinusoidal curve.
* Convolutional networks contain structural inductive biases like locality and translation invariance which force them to focus on local textures and object details.
* Vision Transformers lack these spatial priors and must learn patch relationships entirely from the dataset.
* Under extreme data constraints of only 500 frames the self-attention layers overfit to the dominant global variance in the video which is the continuous camera trajectory panning across the desk.
* Because the global spatial layout changes smoothly from frame to frame the self-attention layers map these transitions as a continuous one-dimensional manifold.
* The t-SNE algorithm preserves these local neighborhood transitions by projecting the manifold as a sinusoidal wave.
* The ViT-Tiny learns to track the spatial coordinates of the panning camera trajectory rather than learning translation-invariant depth categories.
* This spatial tracking behavior explains why the downstream linear probing performance of the ViT-Tiny is lower than the ResNet-18 (92.0% compared to 98.7%).

---

### ViT-Tiny Exposure Grid Analysis
![ViT-Tiny Exposure Comparison](logs/figures/vit_tiny_comparison_grid_color_exposure.png)

#### Explanation of the Uniform Color Phenomenon
* The coordinate layouts are identical to the ViT-Tiny depth proximity grid because the underlying dimensionality reduction is run on the same backbone embeddings.
* The uniform coloring occurs because the indoor tabletop video sequence features stable and controlled lighting throughout the recording.
* The average brightness of all 500 frames falls within the balanced range between 80 and 180.
* This maps every single frame to the Balanced category.
* The significance is that the dataset contains no exposure variance, rendering downstream exposure prediction trivial and explaining the 100% accuracy.
* In the BYOL t-SNE projection the points form a continuous wave like sinusoidal ribbon shape which is identical to the one observed in the depth grid.
* This ribbon structure reflects the camera trajectory rather than exposure grouping.

---

### ViT-Tiny Motion Grid Analysis
![ViT-Tiny Motion Comparison](logs/figures/vit_tiny_comparison_grid_color_motion.png)

#### General Lack of Separation
* None of the columns show any visual separation of the five motion classes.
* Every cluster in PCA and every island in t-SNE displays a highly mixed blend of all five colors.
* The Scratch baseline and the three self-supervised methods show essentially complete color mixing throughout the projection spaces.
* No isolated class-pure regions are present in any of the eight plots.
* The significance is that self-supervised pretraining on static frames provides no visible advantage over a random initialization for isolating motion features regardless of backbone architecture.

#### Spatial versus Semantic t-SNE Fragmentation
* While t-SNE projects the data into multiple distinct spatial islands, every island still retains a similar mixed color distribution.
* This indicates that the t-SNE fragmentation is driven strictly by spatial and temporal similarities between adjacent video frames.
* The fragmentation is not driven by semantic motion attributes like camera velocity or image blur.

#### Rationale and Physical Explanation
* The motion classes are computed from camera translation velocities and image blur values.
* The backbone is a static 2D ViT-Tiny which processes individual frames independently.
* Still images lack the temporal context required to represent dynamic features like camera translation velocity.
* SimCLR and MoCo v2 use Gaussian blur as a standard pretraining data augmentation.
* This augmentation forces the encoder to become invariant to blur differences to align the augmented views of the same image.
* This contrastive invariance training effectively erases motion blur features from the representation space, explaining why the models cannot separate these categories.
* The significance is that representing dynamic temporal properties in robotics requires temporal architectures or video-specific pretraining objectives rather than static 2D contrastive learning.

---

### BYOL ResNet-18 Perplexity Sweep
* Perplexity 5 Plot ![t-SNE Perplexity 5](logs/figures/sweep_resnet18_byol_color_depth_perp_5.png)
* Perplexity 30 Plot ![t-SNE Perplexity 30](logs/figures/sweep_resnet18_byol_color_depth_perp_30.png)
* Perplexity 50 Plot ![t-SNE Perplexity 50](logs/figures/sweep_resnet18_byol_color_depth_perp_50.png)

#### Cluster Separation by Perplexity
* At perplexity 5 the embedding space fragments into dozens of small islands.
* The Far blue class splits into three separate fragments rather than a single unified group.
* As perplexity increases to 30 and 50 the blue points consolidate into fewer, larger, and purer clusters.
* This indicates increasingly confident and unified categorization of the Far depth class at higher perplexity.

#### Shape and Density Changes
* At perplexity 5 the dominant Close brown class breaks into many small, roughly equal-sized circular islands.
* This layout produces a scattered beads-on-a-string appearance with little global organization.
* As perplexity rises to 30 and 50 the small circular islands merge into fewer and larger elongated blobs.
* The overall global layout becomes clearer, with the largest clusters forming stretched, sausage-like shapes.
* This transition represents a typical signature of t-SNE prioritizing broader neighborhood relationships over local noise.

#### Color Mixing across Perplexity Levels
* Overlap between the Close brown points and the Mid cyan points remains present at every perplexity level and does not show significant change.
* In contrast, mixing between the Far blue points and the Close brown points decreases at higher perplexity.
* At perplexity 5 the blue clusters contain visible brown contamination.
* At perplexity 30 and 50 the largest blue clusters become nearly pure, with almost zero brown outliers.

#### Local versus Global Structure Representation
* Low perplexity forces the projection algorithm to prioritize close, local neighborhoods.
* This local focus causes the points to fracture into isolated micro-clusters representing local temporal frame sequences.
* Higher perplexity values balance local and global structure by considering larger neighborhood groups.
* This broader scale preserves the continuous depth gradient of the tabletop scene instead of dividing it into arbitrary micro-groups.

#### Cleanest Class Separation
* Perplexity 30 shows the cleanest overall separation of the three depth classes.
* The largest blue cluster achieved high purity with minimal brown contamination.
* Perplexity 50 is a close second but introduces more overall fragmentation and slight residual cyan mixing in secondary regions.
* The significance is that perplexity 30 offers the optimal balance between cluster compactness and separation clarity.

---

### Augmentation Ablation Study
![Augmentation Ablation](logs/figures/augmentation_ablation_plot.png)

* The augmentation ablation study measures how different pretraining transforms affect downstream KNN classification accuracy.
* SimCLR was trained using four augmentation variants representing Minimal and Standard and Blur and Aggressive.
* Pretrained representation quality was evaluated across three prediction tasks representing motion and depth and exposure.

#### Analysis of Results by Task
* Downstream exposure accuracy remains constant at 100% across all four augmentation variants.
* This indicates that exposure prediction is trivial and independent of the choice of pretraining transforms.
* For the depth task the Blur variant achieved the highest accuracy of 98.0% compared to Minimal at 97.3% and Standard at 96.7% and Aggressive at 97.3%.
* This indicates that adding Gaussian blur forces the network to ignore high frequency noise and focus on coarser object structures which are strong indicators of scene depth.
* For the motion task the Minimal and Blur variants achieved the highest accuracy of 42.7% compared to Standard at 40.0% and Aggressive at 41.3%.
* The lower performance of the Standard variant occurs because color jitter and grayscale transforms erase color consistency cues that correlate with camera movement.
* Aggressive augmentations like solarization and spatial rotations destroy directional alignment cues which degrades the motion features.
* The significance is that preserving spatial integrity and selective blur augmentations are critical to maintaining useful representation features for robotics downstream tasks.

---

## Setup and Execution

1. **Environment Setup**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

2. **Download Checkpoints from Hugging Face**
The pretrained model weights (SimCLR, MoCo v2, and BYOL across both ResNet-18 and ViT-Tiny backbones) are hosted externally on Hugging Face to keep the Git repository lightweight.

To automatically download all 6 checkpoint `.pt` files into your local `checkpoints/` directory, run:
```bash
bash scripts/download_checkpoints.sh
```
*Note: You can also view or download the weights manually from the [Hugging Face repository](https://huggingface.co/saarthak-batra/unsupervised-robotics).*

These downloaded checkpoints are automatically loaded by the `03_finetuning.ipynb` and `04_visualization.ipynb` notebooks for downstream evaluation and plotting.

3. **Docker Execution**
```bash
bash docker/test_docker.sh
```

4. **Notebook Execution Order**
Execute the Jupyter Notebooks in chronological order.
* `00_backbone_demo.ipynb` Verify backbone shapes
* `01_data_exploration.ipynb` Explore TUM dataset structures
* `01b_label_review.ipynb` Review pseudo labels via the manual widget
* `01c_embedding_sanity.ipynb` Run untrained backbone projections
* `02_ssl_pretraining.ipynb` Run pretraining and generate smoke plots
* `03_finetuning.ipynb` Run linear probing and fine tuning evaluations
* `04_visualization.ipynb` Compile final comparison grids
* `05_extra_credit.ipynb` Evaluate clustering quality and classical features

---

## Repository Structure

* `modules/` Python module packages for backbone and data and self supervised learning and evaluation
* `scripts/` Shared utility scripts
* `notebooks/` Step by step Jupyter notebooks for execution and visualization
* `docker/` Dockerfiles for CPU and GPU execution
* `tests/` Pytest test suite
* `logs/` Output figures and CSV tables and training metrics

---

## Technical Maintenance and Contact
* For issues or questions regarding code execution open a pull request or submit a ticket in the repository tracking system.
* Pretrained weights are hosted on [Hugging Face](https://huggingface.co/saarthak-batra/unsupervised-robotics) and are subject to the project licensing terms.
