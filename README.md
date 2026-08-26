# Musculoskeletal Fracture Detection System (AI/ML)

An end-to-end deep learning system for automated bone fracture detection in musculoskeletal radiographs with explainable AI (Grad-CAM) and experiment tracking via Weights & Biases.

> **Disclaimer:** This project is an educational and research prototype developed to study Computer Vision, Transfer Learning, and Medical-AI evaluation methodologies. It is not intended for clinical diagnostic use.

---

## 🎯 Key Objectives
- **Computer Vision & CNN Foundations:** Building and understanding custom convolutional architectures from first principles.
- **Transfer Learning:** Fine-tuning ResNet and EfficientNet backbones for radiographic image classification.
- **Clinically Rigorous Evaluation:** Tracking Sensitivity/Recall, Specificity, ROC-AUC, and Precision-Recall tradeoffs to minimize critical False Negatives.
- **Explainable AI (XAI):** Implementing Grad-CAM to visualize model attention maps on X-rays.
- **Experiment Tracking:** Logging hyperparameter configs, loss curves, confusion matrices, and Grad-CAM visualizations to Weights & Biases (W&B).
- **Deployment:** Packaging the final model into an interactive inference application.

---

## 📁 Repository Structure
```text
├── .gitignore               # Excludes large binaries, checkpoints, data
├── requirements.txt         # Project dependencies
├── README.md                # Project overview and instructions
├── docs/
│   └── project_journal.md   # Running project log, concepts, and W&B registry
├── configs/                 # YAML configuration files for experiments
├── data/
│   ├── raw/                 # Downloaded raw datasets (gitignored)
│   └── processed/           # Processed manifests and splits
├── src/                     # Core codebase (Dataset, Models, Train, Explainability)
├── notebooks/               # Data exploration and analysis scripts
└── checkpoints/             # Model weights (gitignored, tracked in W&B)
```

---

## ⚙️ Setup & Installation
```bash
# Clone the repository
git clone <repo-url>
cd "Fracture detection"

# Install dependencies
pip install -r requirements.txt
```
