# Fracture Detection System — Project Journal & Learning Log

## Project Mission
Build an end-to-end, clinically aware fracture detection system on musculoskeletal radiographs to understand:
- Deep Learning & Computer Vision principles (from custom CNNs to Transfer Learning with ResNet and EfficientNet).
- Medical-AI evaluation metrics (Sensitivity/Recall, Specificity, Precision, F1, ROC-AUC, Calibration).
- Explainable AI using Grad-CAM to visualize model attention.
- Professional experiment tracking, hyperparameter tuning, and model comparison with Weights & Biases (W&B).
- End-to-end deployment via a clean inference application.

---

## Hardware & Environment
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM, CUDA 12.6, PyTorch 2.13+cu126)
- **Framework:** PyTorch & Torchvision with Automatic Mixed Precision (`torch.amp`)
- **Experiment Tracker:** Weights & Biases (`wandb`)
- **Version Control:** Git

---

## Key Decisions & Log

### Phase 0: Foundations & Dataset Selection
- **Selected Dataset:** Bone Fracture Multi-Region X-ray Dataset (`bmadushanirodrigo/fracture-multi-region-x-ray-data`) from Kaggle (~10,580 raw images).
- **Target Variable:** Binary Classification ($0 = \text{Normal}$, $1 = \text{Fractured}$).
- **Evaluation Priority:** In medical imaging, **False Negatives (FN)** carry high clinical risk (missed fractures). We optimize for **Sensitivity (Recall)** and **ROC-AUC** while maintaining acceptable **Specificity**, avoiding the misleading metric of overall accuracy on imbalanced distributions.

### Phase 1: Data Exploration & Integrity Audit (Major Finding!)
- **Dataset Audit Discovery:** An MD5 hash cross-check revealed **6,693 duplicate images** across the raw Kaggle train/val/test splits (e.g. 695 out of 829 validation images were duplicates of training images!). A model evaluated on the raw splits would have suffered massive **data leakage** and reported fake ~98% accuracy.
- **Remediation:** We built `src/prepare_splits.py` to deduplicate down to **3,888 unique images** and generated a clean **Stratified 70/15/15 Split**:
  - **Train:** 2,720 images (41.32% fractured)
  - **Validation:** 584 images (41.27% fractured)
  - **Test:** 584 images (41.27% fractured)
  - **Data Leakage:** Verified 0 duplicate hashes across splits.
- **I/O Latency Optimization:** Built `src/preprocess_cache.py` to downsample raw high-res images to $224 \times 224$, eliminating I/O bottlenecks and loading datasets directly into RAM tensors.

### Phase 2: Custom Baseline CNN Benchmark
- **Architecture:** 4-Stage CNN (Conv3x3 + BatchNorm + ReLU + MaxPool) $\rightarrow$ `AdaptiveAvgPool2d((1, 1))` $\rightarrow$ Linear(256 $\rightarrow$ 1). Total parameters: $389,153$.
- **Training Setup:** 10 epochs, Adam (lr=1e-3), Cosine Annealing, `BCEWithLogitsLoss`, Automatic Mixed Precision on RTX 3050 GPU.

---

## Experiment Registry (W&B)

| Run ID | Model Architecture | Pretrained? | Img Size | Batch Size | LR | Optim | Val Loss | Sensitivity (Recall) | Specificity | ROC-AUC | Notes / Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cnn-baseline-v1` | Custom 4-Stage CNN | No (Scratch) | 224 | 64 | 1e-3 | Adam | 0.2214 | 91.29% | 94.75% | **0.9776** | Solid baseline benchmark! 21 false negatives out of 241 fractures on test set. |

---

## Key Medical-AI Concepts Mastered
1. **Accuracy Paradox:** A model predicting only the majority class can achieve high accuracy while having $0\%$ clinical utility.
2. **Data Leakage & Cross-Split Contamination:** Duplicate samples across train/val/test artificially inflate evaluation metrics and cause disastrous failures when deployed.
3. **Channel Standardization:** Radiographs can be saved in single-channel grayscale or multi-channel RGB/RGBA; preprocessors must strictly normalize color depth.
4. **VRAM Memory Dynamics:** Activations dominate GPU memory during backprop; mixed precision and batch size tuning prevent CUDA OOM.
5. **Global Average Pooling:** Replaces expensive dense flatten layers, reduces parameter count, acts as spatial regularizer, and powers Grad-CAM heatmaps.
6. **BCEWithLogitsLoss Numerical Stability:** Uses the Log-Sum-Exp trick to eliminate floating-point saturation and `NaN` gradients.
