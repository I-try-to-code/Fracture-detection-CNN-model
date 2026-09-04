"""
Explainable AI (XAI) Engine with Grad-CAM (Gradient-Weighted Class Activation Mapping)
Generates high-resolution heatmaps overlaid on radiographs to verify model attention.
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.models import get_baseline_cnn, get_transfer_model
from src.dataset import IMAGENET_MEAN, IMAGENET_STD

class GradCAM:
    """
    Grad-CAM implementation for PyTorch CNNs & Transfer Backbones.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        self._register_hooks()
        
    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
            
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        
    def generate_cam(self, input_tensor, temperature=1.0):
        """
        Generates a 2D Grad-CAM heatmap normalized to [0, 1] and calibrated probability.
        """
        self.model.eval()
        self.model.zero_grad()
        
        logits = self.model(input_tensor) # [1, 1]
        
        # Target logit for binary classification
        target_score = logits[0, 0]
        target_score.backward(retain_graph=True)
        
        # 1. Global Average Pooling of Gradients (Channel Importance Weights alpha_k)
        # gradients shape: [1, C, H, W]
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True) # [1, C, 1, 1]
        
        # 2. Weighted combination of activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True) # [1, 1, H, W]
        
        # 3. Apply ReLU (we only care about features with positive influence on fracture score)
        cam = F.relu(cam)
        
        # 4. Upsample to input resolution
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        
        # 5. Min-Max Normalization to [0, 1]
        if np.max(cam) - np.min(cam) > 1e-8:
            cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam))
        else:
            cam = np.zeros_like(cam)
            
        pred_prob = torch.sigmoid(logits / temperature).item()
        return cam, pred_prob

def overlay_cam_on_image(img_rgb, cam_mask, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Overlays a Grad-CAM heatmap on an original RGB image.
    """
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_mask), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    img_float = np.float32(img_rgb) / 255.0 if img_rgb.max() > 1.0 else np.float32(img_rgb)
    heatmap_float = np.float32(heatmap) / 255.0
    
    overlay = (1 - alpha) * img_float + alpha * heatmap_float
    overlay = np.uint8(np.clip(overlay * 255, 0, 255))
    return overlay, heatmap

def get_target_layer_for_model(model, arch_name):
    """
    Extracts the optimal final convolutional layer for Grad-CAM.
    """
    arch_lower = arch_name.lower()
    if "efficientnet" in arch_lower:
        # Final inverted residual block in EfficientNet-B0
        return model.backbone.features[-1]
    elif "resnet" in arch_lower:
        # Final bottleneck layer in ResNet-50
        return model.backbone.layer4[-1]
    elif "baseline" in arch_lower:
        # Stage 4 conv in Custom CNN
        return model.stage4[0]
    else:
        raise ValueError(f"Unknown architecture for Grad-CAM: {arch_name}")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Grad-CAM on Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    # 1. Load Champion Model (EfficientNet-B0 Robust v2)
    ckpt_path = PROJECT_ROOT / "checkpoints" / "efficientnet-robust-v2" / "best_model.pth"
    model = get_transfer_model("efficientnet_b0", pretrained=False)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(device)
    model.eval()
    
    target_layer = get_target_layer_for_model(model, "efficientnet_b0")
    gradcam = GradCAM(model, target_layer)
    
    # 2. Load Test Manifest
    proc_dir = PROJECT_ROOT / "data" / "processed"
    test_manifest_path = proc_dir / ("test_cached_manifest.csv" if (proc_dir / "test_cached_manifest.csv").exists() else "test_manifest.csv")
    test_df = pd.read_csv(test_manifest_path)
    
    # 3. Select Representative Cases: True Positives (Fractures) and True Negatives (Normal)
    fracture_samples = test_df[test_df["label"] == 1].head(4)
    normal_samples = test_df[test_df["label"] == 0].head(2)
    sample_df = pd.concat([fracture_samples, normal_samples]).reset_index(drop=True)
    
    out_dir = PROJECT_ROOT / "docs" / "visualizations" / "gradcam"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(len(sample_df), 3, figsize=(14, 4 * len(sample_df)))
    
    print("\nGenerating Grad-CAM Overlays for Sample Radiographs...")
    for idx, row in sample_df.iterrows():
        img_path = row["cached_filepath"] if "cached_filepath" in row else row["filepath"]
        true_label = "FRACTURED" if row["label"] == 1 else "NORMAL"
        
        # Load and preprocess image
        with Image.open(img_path) as pil_img:
            pil_img = pil_img.convert("RGB").resize((224, 224))
            raw_rgb = np.array(pil_img)
            
        # Normalize tensor for model input
        norm_img = (raw_rgb / 255.0 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
        input_tensor = torch.tensor(norm_img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(device)
        
        # Generate Grad-CAM
        cam, pred_prob = gradcam.generate_cam(input_tensor)
        overlay, heatmap = overlay_cam_on_image(raw_rgb, cam, alpha=0.45)
        
        pred_label = "FRACTURED" if pred_prob >= 0.5 else "NORMAL"
        confidence_text = f"P(Fracture) = {pred_prob * 100:.1f}%"
        
        # Subplot 1: Original X-Ray
        axes[idx, 0].imshow(raw_rgb)
        axes[idx, 0].set_title(f"Case #{idx+1} — Original Radiograph\nTrue Label: {true_label}", fontsize=11, fontweight="bold")
        axes[idx, 0].axis("off")
        
        # Subplot 2: Grad-CAM Heatmap
        axes[idx, 1].imshow(heatmap)
        axes[idx, 1].set_title(f"Grad-CAM Heatmap (features[-1])\nPeak Activation: {cam.max():.2f}", fontsize=11)
        axes[idx, 1].axis("off")
        
        # Subplot 3: Anatomical Overlay
        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title(f"Diagnostic Overlay (AI Attention)\nPred: {pred_label} ({confidence_text})", fontsize=11, fontweight="bold", color="darkgreen" if pred_label == true_label else "red")
        axes[idx, 2].axis("off")
        
        print(f"Case #{idx+1}: True={true_label} | Pred={pred_label} ({confidence_text}) | Peak Attention: {cam.max():.3f}")
        
    plt.tight_layout()
    output_fig_path = out_dir / "gradcam_clinical_verification.png"
    plt.savefig(output_fig_path, dpi=200, bbox_inches="tight")
    plt.close()
    
    print(f"\nSaved Grad-CAM Clinical Verification Grid to: {output_fig_path}\n")

if __name__ == "__main__":
    main()
