"""
Utility Functions: Reproducibility, Checkpointing, and Medical-AI Metrics
"""
import os
import random
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

def set_seed(seed=42):
    """Ensures deterministic reproducibility across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    print(f"Random seed set to: {seed} (CUDA deterministic enabled)")

def compute_medical_metrics(y_true, y_probs, threshold=0.5):
    """
    Computes a comprehensive suite of medical classification metrics:
    - Sensitivity (Recall)
    - Specificity
    - Precision (PPV)
    - F1 Score
    - Accuracy
    - ROC-AUC
    - Confusion Matrix components (TP, FP, TN, FN)
    """
    y_true = np.array(y_true).astype(int)
    y_probs = np.array(y_probs).astype(float)
    y_preds = (y_probs >= threshold).astype(int)
    
    cm = confusion_matrix(y_true, y_preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    # Specificity = TN / (TN + FP)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # Sensitivity (Recall) = TP / (TP + FN)
    sensitivity = recall_score(y_true, y_preds, zero_division=0)
    
    # Precision = TP / (TP + FP)
    precision = precision_score(y_true, y_preds, zero_division=0)
    
    # F1 Score
    f1 = f1_score(y_true, y_preds, zero_division=0)
    
    # Accuracy
    acc = accuracy_score(y_true, y_preds)
    
    # ROC-AUC (Requires predicted probabilities, not thresholded binary labels)
    try:
        roc_auc = roc_auc_score(y_true, y_probs)
    except ValueError:
        roc_auc = 0.5 # Fallback if single class present
        
    return {
        "accuracy": float(acc),
        "sensitivity": float(sensitivity), # Recall
        "recall": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "confusion_matrix": cm.tolist()
    }

def save_checkpoint(state, is_best, checkpoint_dir, filename="checkpoint.pth"):
    """Saves model weights and optimizer state."""
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)
    
    filepath = ckpt_path / filename
    torch.save(state, filepath)
    
    if is_best:
        best_path = ckpt_path / "best_model.pth"
        torch.save(state, best_path)
        print(f" Saved new BEST model checkpoint to: {best_path}")

if __name__ == "__main__":
    # Test metric computation with synthetic values
    dummy_true = [0, 1, 0, 1, 1, 0, 1, 0, 0, 1]
    dummy_probs = [0.1, 0.9, 0.2, 0.8, 0.4, 0.1, 0.85, 0.6, 0.3, 0.95]
    metrics = compute_medical_metrics(dummy_true, dummy_probs, threshold=0.5)
    print("Testing compute_medical_metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
