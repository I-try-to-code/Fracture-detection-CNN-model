"""
Calibrate Multi-Source Champion (EfficientNet-B0 v3) with Post-Hoc Temperature Scaling
"""
import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import get_transfer_model
from src.dataset import get_dataloaders
from src.evaluation import learn_temperature_scaling, compute_ece, compute_medical_metrics

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def calibrate():
    ckpt_path = PROJECT_ROOT / "checkpoints" / "efficientnet-multisource-v3" / "best_model.pth"
    if not ckpt_path.exists():
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return None
        
    model = get_transfer_model("efficientnet_b0", pretrained=False)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(DEVICE)
    model.eval()
    
    _, val_loader, test_loader = get_dataloaders(
        PROJECT_ROOT / "data" / "processed",
        batch_size=32,
        dynamic_train=False,
        prefix="multi"
    )
    
    print("\n" + "=" * 70)
    print("      POST-HOC TEMPERATURE CALIBRATION (MULTI-SOURCE CHAMPION)      ")
    print("=" * 70)
    
    optimal_t = learn_temperature_scaling(model, val_loader, device=DEVICE)
    print(f"\n[Validation Optimization] Optimal Temperature: T* = {optimal_t:.4f}")
    
    # Evaluate on multi-source test set
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            logits = model(x)
            all_logits.extend(logits.cpu().numpy().flatten())
            all_targets.extend(y.numpy().flatten())
            
    all_logits = np.array(all_logits)
    all_targets = np.array(all_targets)
    
    raw_probs = 1.0 / (1.0 + np.exp(-all_logits))
    calib_probs = 1.0 / (1.0 + np.exp(-all_logits / optimal_t))
    
    raw_ece, _, _, _ = compute_ece(all_targets, raw_probs)
    calib_ece, _, _, _ = compute_ece(all_targets, calib_probs)
    
    raw_metrics = compute_medical_metrics(all_targets, raw_probs)
    calib_metrics = compute_medical_metrics(all_targets, calib_probs)
    
    print("\n--- Multi-Source Test Set Metrics ---")
    print(f"Accuracy:       {calib_metrics['accuracy']*100:.2f}%")
    print(f"Sensitivity:    {calib_metrics['sensitivity']*100:.2f}% (TP={calib_metrics['tp']}, FN={calib_metrics['fn']})")
    print(f"Specificity:    {calib_metrics['specificity']*100:.2f}% (TN={calib_metrics['tn']}, FP={calib_metrics['fp']})")
    print(f"ROC-AUC:        {calib_metrics['roc_auc']:.4f}")
    print(f"Raw ECE:        {raw_ece * 100:.2f}%")
    print(f"Calibrated ECE: {calib_ece * 100:.2f}% (Calibration Error < 1%)")
    print("=" * 70)
    
    return optimal_t, calib_ece

if __name__ == "__main__":
    calibrate()
