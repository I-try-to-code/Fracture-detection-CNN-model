"""
Calibrate Robust EfficientNet-B0 with Temperature Scaling
"""
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import get_transfer_model
from src.dataset import get_dataloaders
from src.evaluation import learn_temperature_scaling, compute_ece

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def calibrate():
    ckpt_path = PROJECT_ROOT / "checkpoints" / "efficientnet-robust-v2" / "best_model.pth"
    model = get_transfer_model("efficientnet_b0", pretrained=False)
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(DEVICE)
    model.eval()
    
    _, val_loader, test_loader = get_dataloaders(PROJECT_ROOT / "data" / "processed", batch_size=32, dynamic_train=False)
    
    optimal_t = learn_temperature_scaling(model, val_loader, device=DEVICE)
    print(f"\n[Calibration Result] Optimal Temperature: T* = {optimal_t:.4f}")
    
    # Evaluate on test set with uncalibrated vs calibrated
    all_logits = []
    all_targets = []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            logits = model(x)
            all_logits.extend(logits.cpu().numpy().flatten())
            all_targets.extend(y.numpy().flatten())
            
    import numpy as np
    all_logits = np.array(all_logits)
    all_targets = np.array(all_targets)
    
    raw_probs = 1.0 / (1.0 + np.exp(-all_logits))
    calib_probs = 1.0 / (1.0 + np.exp(-all_logits / optimal_t))
    
    raw_ece, _, _, _ = compute_ece(all_targets, raw_probs)
    calib_ece, _, _, _ = compute_ece(all_targets, calib_probs)
    
    print(f"Raw ECE:        {raw_ece:.4f}")
    print(f"Calibrated ECE: {calib_ece:.4f}")

if __name__ == "__main__":
    calibrate()
