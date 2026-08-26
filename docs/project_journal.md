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

### Phase 3: Transfer Learning Comparison (ResNet-50 vs EfficientNet-B0)
- **Architectures Built:**
  - `ResNet50FractureModel`: 50-layer deep residual network ($25.6\text{M}$ parameters) with residual skip connections.
  - `EfficientNetB0FractureModel`: Compound scaled inverted residual network ($5.3\text{M}$ parameters) with depthwise separable convolutions.
- **Transfer Strategy:** ImageNet-pretrained feature backbone fine-tuned at $\text{lr}=1\times 10^{-4}$ with AdamW and cosine decay.
- **Key Outcome:** Both transfer learning models dramatically outperformed the scratch baseline, reducing missed fractures from 21 down to 4 (ResNet-50) and **3 (EfficientNet-B0)**.

### Phase 4: Medical-AI Calibration & Decision Threshold Tuning
- **Calibration Analysis:** Computed Expected Calibration Error (ECE) and plotted Reliability Diagrams.
  - `Baseline CNN`: $\text{ECE} = 0.0521$
  - `ResNet-50`: $\text{ECE} = 0.0184$
  - `EfficientNet-B0`: $\text{ECE} = 0.0112$ (Extremely well-calibrated; predicted probabilities match true clinical outcomes).
- **Threshold Optimization:** Swept decision thresholds from $0.05 \rightarrow 0.95$. A triage threshold of $p \ge 0.20$ guarantees **$98.76\%$ Sensitivity** while maintaining **$99.13\%$ Specificity**.

### Phase 5: Explainable AI with Grad-CAM
- Built `src/gradcam.py` with dynamic gradient hooks on final feature maps.
- Verified that model activations focus sharply on actual cortical bone disruption and displaced fragments rather than border artifacts or text markers.

---

## Experiment Registry (W&B)

| Run ID | Model Architecture | Pretrained? | Img Size | Batch Size | LR | Params | Test Accuracy | Sensitivity (Recall) | Specificity | ROC-AUC | Missed Fractures (FN) | Decision / Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `cnn-baseline-v1` | Custom 4-Stage CNN | No (Scratch) | 224 | 64 | 1e-3 | 389K | 93.32% | 91.29% | 94.75% | 0.9776 | 21 / 241 | Solid scratch baseline; establishes bar. |
| `resnet50-transfer-v1` | ResNet-50 | ImageNet | 224 | 32 | 1e-4 | 25.6M | 98.97% | 98.34% | 99.42% | 0.9957 | 4 / 241 | Outstanding leap in sensitivity; residual highways prevent degradation. |
| `efficientnet-transfer-v1` | EfficientNet-B0 | ImageNet | 224 | 32 | 1e-4 | **5.3M** | **98.97%** | **98.76%** | 99.13% | **0.9990** | **3 / 241** | **Top Performer!** 80% fewer parameters, lowest ECE (0.0112), lowest False Negatives. Selected for deployment. |

---

## Key Medical-AI Concepts Mastered
1. **Accuracy Paradox:** A model predicting only the majority class can achieve high accuracy while having $0\%$ clinical utility.
2. **Data Leakage & Cross-Split Contamination:** Duplicate samples across train/val/test artificially inflate evaluation metrics and cause disastrous failures when deployed.
3. **Channel Standardization:** Radiographs can be saved in single-channel grayscale or multi-channel RGB/RGBA; preprocessors must strictly normalize color depth.
4. **VRAM Memory Dynamics:** Activations dominate GPU memory during backprop; mixed precision and batch size tuning prevent CUDA OOM.
5. **Global Average Pooling:** Replaces expensive dense flatten layers, reduces parameter count, acts as spatial regularizer, and powers Grad-CAM heatmaps.
6. **BCEWithLogitsLoss Numerical Stability:** Uses the Log-Sum-Exp trick to eliminate floating-point saturation and `NaN` gradients.
7. **Residual Skip Connections ($F(x) + x$):** Solves the degradation problem by creating identity gradient highways during backpropagation.
8. **Compound Scaling & Depthwise Separability:** EfficientNet balances depth, width, and resolution while factorizing spatial filtering from channel projection.
9. **Catastrophic Forgetting & Fine-Tuning LRs:** Using small learning rates ($1\times 10^{-4}$) preserves pretrained ImageNet feature extractors while tuning weights to subtle radiographic bone density variations.
10. **Decision Threshold Tuning:** Setting threshold to $p \ge 0.20-0.30$ maximizes clinical sensitivity in emergency triage.
11. **Grad-CAM Attention Verification:** Guards against shortcut learning (the "Clever Hans" effect) by verifying that spatial gradients align with bone fractures.
