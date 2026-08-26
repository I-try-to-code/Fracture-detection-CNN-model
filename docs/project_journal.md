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
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (4GB VRAM, CUDA capable)
- **Framework:** PyTorch & Torchvision
- **Experiment Tracker:** Weights & Biases (`wandb`)
- **Version Control:** Git (code & documentation in git; large datasets and binary weights in dedicated folders / W&B artifacts)

---

## Key Decisions & Log

### Phase 0: Foundations & Dataset Selection
- **Selected Dataset:** Bone Fracture Multi-Region X-ray Dataset (`bmadushanirodrigo/fracture-multi-region-x-ray-data`) from Kaggle (~10,580 images across anatomical regions).
- **Target Variable:** Binary Classification
  - $y = 0$: Non-Fractured / Normal
  - $y = 1$: Fractured
- **Evaluation Priority:** In medical imaging, **False Negatives (FN)** carry the highest clinical risk (missed fractures). We optimize for **Sensitivity (Recall)** and **ROC-AUC** while maintaining acceptable **Specificity**, avoiding the misleading metric of overall accuracy on imbalanced distributions.
- **Hardware Architecture Strategy:** With 4GB VRAM, we use $224 \times 224$ image resolution, batch size $\in [16, 32]$, and **Automatic Mixed Precision (`torch.amp`)** to conserve memory and accelerate throughput.

---

## Experiment Registry (W&B)

| Run ID | Model Architecture | Pretrained? | Img Size | Batch Size | LR | Optim | Val Loss | Sensitivity (Recall) | Specificity | ROC-AUC | Notes / Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| *Pending* | Baseline CNN | No | 224 | 32 | 1e-3 | Adam | - | - | - | - | Initial benchmark |

---

## Key Medical-AI Concepts Mastered
1. **Accuracy Paradox:** A model predicting only the majority class can achieve high accuracy while having $0\%$ clinical utility.
2. **Patient-Level Data Leakage:** Multiple X-rays of the same patient must never cross the train/validation boundary to prevent the model from memorizing patient anatomy or machine artifacts instead of pathology.
3. **VRAM Memory Dynamics:** Activations dominate GPU memory during backprop; mixed precision and batch size tuning prevent CUDA OOM.
