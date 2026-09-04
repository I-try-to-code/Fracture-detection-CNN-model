"""
Diagnostic script to inspect raw logit distributions and test calibration on real normal vs fractured images.
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import get_baseline_cnn, get_transfer_model
from src.dataset import get_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def diagnose(arch_name, ckpt_path):
    print(f"\n" + "=" * 60)
    print(f"Diagnosing Model: {arch_name}")
    print(f"=" * 60)
    
    if arch_name == "baseline_cnn":
        model = get_baseline_cnn()
    elif arch_name == "resnet50":
        model = get_transfer_model("resnet50", pretrained=False)
    elif arch_name == "efficientnet_b0":
        model = get_transfer_model("efficientnet_b0", pretrained=False)
        
    ckpt = torch.load(ckpt_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.to(DEVICE)
    model.eval()
    
    loaders = get_dataloaders(PROJECT_ROOT / "data" / "processed", batch_size=64, preload_ram=True)
    test_loader = loaders["test"]
    
    all_logits = []
    all_probs = []
    all_targets = []
    
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(DEVICE)
            logits = model(x)
            probs = torch.sigmoid(logits)
            all_logits.extend(logits.cpu().numpy().flatten())
            all_probs.extend(probs.cpu().numpy().flatten())
            all_targets.extend(y.numpy().flatten())
            
    all_logits = np.array(all_logits)
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    
    norm_mask = all_targets == 0
    frac_mask = all_targets == 1
    
    print(f"Normal (0) Samples Count:    {np.sum(norm_mask)}")
    print(f"Normal Probs - Mean: {np.mean(all_probs[norm_mask]):.4f} | Median: {np.median(all_probs[norm_mask]):.4f} | Max: {np.max(all_probs[norm_mask]):.4f}")
    print(f"Normal Logits - Mean: {np.mean(all_logits[norm_mask]):.4f} | Min: {np.min(all_logits[norm_mask]):.4f} | Max: {np.max(all_logits[norm_mask]):.4f}")
    
    print(f"\nFracture (1) Samples Count:  {np.sum(frac_mask)}")
    print(f"Fracture Probs - Mean: {np.mean(all_probs[frac_mask]):.4f} | Median: {np.median(all_probs[frac_mask]):.4f} | Min: {np.min(all_probs[frac_mask]):.4f}")
    print(f"Fracture Logits - Mean: {np.mean(all_logits[frac_mask]):.4f} | Min: {np.min(all_logits[frac_mask]):.4f} | Max: {np.max(all_logits[frac_mask]):.4f}")

if __name__ == "__main__":
    ckpts = {
        "baseline_cnn": PROJECT_ROOT / "checkpoints" / "cnn-baseline-v1" / "best_model.pth",
        "resnet50": PROJECT_ROOT / "checkpoints" / "resnet50-transfer-v1" / "best_model.pth",
        "efficientnet_b0": PROJECT_ROOT / "checkpoints" / "efficientnet-transfer-v1" / "best_model.pth"
    }
    for name, path in ckpts.items():
        if path.exists():
            diagnose(name, path)
