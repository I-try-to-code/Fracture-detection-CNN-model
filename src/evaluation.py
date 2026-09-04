"""
Comprehensive Medical-AI Evaluation Suite:
- Decision Threshold Sweep & Cost-Sensitive Optimization
- Expected Calibration Error (ECE) & Reliability Metrics
- ROC Curves, Precision-Recall Curves, and Metric Leaderboard
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve,
    average_precision_score, confusion_matrix
)

from src.dataset import load_tensors_into_ram
from src.models import get_baseline_cnn, get_transfer_model
from src.utils import compute_medical_metrics

def compute_ece(targets, probs, n_bins=10):
    """
    Computes Expected Calibration Error (ECE) and bin statistics.
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        in_bin = (probs >= bin_lower) & (probs < bin_upper) if i < n_bins - 1 else (probs >= bin_lower) & (probs <= bin_upper)
        bin_count = np.sum(in_bin)
        
        if bin_count > 0:
            bin_acc = np.mean(targets[in_bin])
            bin_conf = np.mean(probs[in_bin])
            bin_error = np.abs(bin_acc - bin_conf)
            ece += (bin_count / len(targets)) * bin_error
            
            bin_accuracies.append(bin_acc)
            bin_confidences.append(bin_conf)
            bin_counts.append(bin_count)
        else:
            bin_accuracies.append(0.0)
            bin_confidences.append((bin_lower + bin_upper) / 2.0)
            bin_counts.append(0)
            
    return ece, bin_accuracies, bin_confidences, bin_counts

def learn_temperature_scaling(model, val_loader, device=None):
    """
    Optimizes post-hoc scalar Temperature T to minimize NLL on validation set.
    Calibrates logits so probabilities reflect true empirical clinical confidence.
    """
    if device is None:
        device = next(model.parameters()).device
        
    model.eval()
    all_logits = []
    all_targets = []
    
    with torch.no_grad():
        for images, targets in val_loader:
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits)
            all_targets.append(targets.to(device))
            
    all_logits = torch.cat(all_logits, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    
    # Learn scalar T starting at 1.5
    temperature = torch.nn.Parameter(torch.ones(1, device=device) * 1.5)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.LBFGS([temperature], lr=0.05, max_iter=50)
    
    def eval_loss():
        optimizer.zero_grad()
        # Constrain temperature to be positive
        t = torch.clamp(temperature, min=0.5, max=5.0)
        loss = criterion(all_logits / t, all_targets)
        loss.backward()
        return loss
        
    optimizer.step(eval_loss)
    optimal_t = float(torch.clamp(temperature, min=0.5, max=5.0).item())
    print(f"Optimal Temperature Parameter Learned: T* = {optimal_t:.4f}")
    return optimal_t

def run_threshold_sweep(targets, probs, thresholds=None):
    """
    Sweeps decision thresholds from 0.05 to 0.95 to show the Sensitivity vs Specificity tradeoff.
    """
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
        
    rows = []
    for t in thresholds:
        preds = (probs >= t).astype(int)
        cm = confusion_matrix(targets, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        
        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        acc = (tp + tn) / len(targets)
        f1 = 2 * (prec * sens) / (prec + sens) if (prec + sens) > 0 else 0.0
        youden_j = sens + spec - 1
        
        rows.append({
            "Threshold": f"{t:.2f}",
            "Sensitivity (Recall)": f"{sens * 100:.2f}%",
            "Specificity": f"{spec * 100:.2f}%",
            "Precision": f"{prec * 100:.2f}%",
            "F1-Score": f"{f1:.4f}",
            "Accuracy": f"{acc * 100:.2f}%",
            "Missed Fractures (FN)": fn,
            "False Positives (FP)": fp,
            "Youden's J": f"{youden_j:.4f}"
        })
        
    return pd.DataFrame(rows)

def evaluate_model_checkpoint(arch_name, checkpoint_path, test_loader, device):
    """
    Loads checkpoint and returns true labels and continuous predicted probabilities.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_file}")
        
    checkpoint = torch.load(ckpt_file, map_location=device)
    
    if arch_name == "baseline_cnn":
        model = get_baseline_cnn()
    elif "resnet" in arch_name:
        model = get_transfer_model("resnet50", pretrained=False)
    elif "efficientnet" in arch_name:
        model = get_transfer_model("efficientnet_b0", pretrained=False)
    else:
        raise ValueError(f"Unknown architecture: {arch_name}")
        
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()
    
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            
            all_probs.extend(probs)
            all_targets.extend(targets.numpy().flatten())
            
    return np.array(all_targets), np.array(all_probs)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating models on Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    
    proc_dir = PROJECT_ROOT / "data" / "processed"
    test_manifest = proc_dir / ("test_cached_manifest.csv" if (proc_dir / "test_cached_manifest.csv").exists() else "test_manifest.csv")
    
    print("Loading test set into RAM...", flush=True)
    test_imgs, test_lbls = load_tensors_into_ram(test_manifest, image_size=224, desc="Loading Test Tensors")
    test_dataset = TensorDataset(test_imgs, test_lbls)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    print(f"Test set ready: {len(test_dataset)} images.\n", flush=True)
    
    models_to_eval = [
        ("Baseline Custom CNN", "baseline_cnn", PROJECT_ROOT / "checkpoints" / "cnn-baseline-v1" / "best_model.pth"),
        ("ResNet-50 (Transfer)", "resnet50", PROJECT_ROOT / "checkpoints" / "resnet50-transfer-v1" / "best_model.pth"),
        ("EfficientNet-B0 (Transfer)", "efficientnet_b0", PROJECT_ROOT / "checkpoints" / "efficientnet-transfer-v1" / "best_model.pth")
    ]
    
    results = {}
    
    out_dir = PROJECT_ROOT / "docs" / "visualizations" / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(18, 5))
    
    for idx, (display_name, arch_name, ckpt_path) in enumerate(models_to_eval):
        print(f"Evaluating {display_name}...", flush=True)
        targets, probs = evaluate_model_checkpoint(arch_name, ckpt_path, test_loader, device)
        
        metrics = compute_medical_metrics(targets, probs, threshold=0.5)
        ece, bin_accs, bin_confs, bin_counts = compute_ece(targets, probs, n_bins=10)
        
        results[display_name] = {
            "targets": targets,
            "probs": probs,
            "metrics": metrics,
            "ece": ece
        }
        
        # 1. Plot ROC Curves
        fpr, tpr, _ = roc_curve(targets, probs)
        roc_auc = auc(fpr, tpr)
        
        plt.subplot(1, 3, 1)
        plt.plot(fpr, tpr, lw=2, label=f"{display_name} (AUC = {roc_auc:.4f})")
        
        # 2. Plot Precision-Recall Curves
        precision, recall, _ = precision_recall_curve(targets, probs)
        pr_auc = average_precision_score(targets, probs)
        
        plt.subplot(1, 3, 2)
        plt.plot(recall, precision, lw=2, label=f"{display_name} (PR-AUC = {pr_auc:.4f})")
        
        # 3. Print Decision Threshold Table for EfficientNet-B0
        if arch_name == "efficientnet_b0":
            print("\n" + "=" * 95, flush=True)
            print("         EFFICIENTNET-B0 CLINICAL DECISION THRESHOLD SWEEP TABLE (584 Test Images)", flush=True)
            print("=" * 95, flush=True)
            sweep_df = run_threshold_sweep(targets, probs)
            print(sweep_df.to_string(index=False), flush=True)
            print("=" * 95 + "\n", flush=True)
            sweep_df.to_csv(out_dir / "efficientnet_threshold_sweep.csv", index=False)
            
    # Finalize ROC Plot
    plt.subplot(1, 3, 1)
    plt.plot([0, 1], [0, 1], color="navy", lw=1.5, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    plt.ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    plt.title("Receiver Operating Characteristic (ROC)", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    
    # Finalize PR Plot
    plt.subplot(1, 3, 2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Sensitivity (Recall)", fontsize=11)
    plt.ylabel("Precision (PPV)", fontsize=11)
    plt.title("Precision-Recall (PR) Curve", fontsize=13, fontweight="bold")
    plt.legend(loc="lower left")
    plt.grid(alpha=0.3)
    
    # Plot Calibration Curves
    plt.subplot(1, 3, 3)
    for display_name, data in results.items():
        targets = data["targets"]
        probs = data["probs"]
        ece = data["ece"]
        
        bin_boundaries = np.linspace(0, 1, 11)
        bin_accs = []
        bin_confs = []
        for i in range(10):
            in_b = (probs >= bin_boundaries[i]) & (probs < bin_boundaries[i+1]) if i < 9 else (probs >= bin_boundaries[i]) & (probs <= bin_boundaries[i+1])
            if np.sum(in_b) > 0:
                bin_accs.append(np.mean(targets[in_b]))
                bin_confs.append(np.mean(probs[in_b]))
        plt.plot(bin_confs, bin_accs, marker='o', lw=2, label=f"{display_name} (ECE={ece:.4f})")
        
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    plt.xlabel("Mean Predicted Confidence", fontsize=11)
    plt.ylabel("Fraction of Positives (Empirical Accuracy)", fontsize=11)
    plt.title("Reliability Diagram (Calibration)", fontsize=13, fontweight="bold")
    plt.legend(loc="upper left")
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = out_dir / "model_comparison_curves.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    
    print(f"Saved publication-grade evaluation curves to: {plot_path}\n", flush=True)

if __name__ == "__main__":
    main()
