"""
Fracture Detection System — Interactive Diagnostic Web Server & Inference Engine
Zero-dependency HTTP server with PyTorch GPU inference and real-time Grad-CAM XAI.
"""
import io
import os
import sys
import json
import base64
import time
from pathlib import Path
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.models import get_baseline_cnn, get_transfer_model
from src.gradcam import GradCAM, overlay_cam_on_image, get_target_layer_for_model
from src.dataset import IMAGENET_MEAN, IMAGENET_STD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Inference Device: {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

# Global model cache to avoid reloading on each request
LOADED_MODELS = {}
GRADCAM_ENGINES = {}

MODEL_METADATA = {
    "efficientnet_multisource_v3": {
        "name": "EfficientNet-B0 (V3 Multi-Center Champion - FracAtlas + Calibrated)",
        "checkpoint": PROJECT_ROOT / "checkpoints" / "efficientnet-multisource-v3" / "best_model.pth",
        "arch": "efficientnet_b0",
        "params": "5.3 Million",
        "test_auc": 0.9748,
        "test_accuracy": "93.55%",
        "test_sens": "81.52%",
        "test_spec": "98.45%",
        "missed_test": "63 / 341",
        "temperature": 0.9157
    },
    "efficientnet_b0": {
        "name": "EfficientNet-B0 (V2 Single-Source Robust)",
        "checkpoint": PROJECT_ROOT / "checkpoints" / "efficientnet-robust-v2" / "best_model.pth",
        "arch": "efficientnet_b0",
        "params": "5.3 Million",
        "test_auc": 0.9981,
        "test_accuracy": "99.14%",
        "test_sens": "98.76%",
        "test_spec": "99.42%",
        "missed_test": "3 / 241",
        "temperature": 0.5560
    },
    "resnet50": {
        "name": "ResNet-50 (Deep Residual)",
        "checkpoint": PROJECT_ROOT / "checkpoints" / "resnet50-transfer-v1" / "best_model.pth",
        "arch": "resnet50",
        "params": "25.6 Million",
        "test_auc": 0.9957,
        "test_accuracy": "98.97%",
        "test_sens": "98.34%",
        "test_spec": "99.42%",
        "missed_test": "4 / 241",
        "temperature": 1.0
    },
    "baseline_cnn": {
        "name": "Custom Baseline CNN (Scratch)",
        "checkpoint": PROJECT_ROOT / "checkpoints" / "cnn-baseline-v1" / "best_model.pth",
        "arch": "baseline_cnn",
        "params": "389 Thousand",
        "test_auc": 0.9776,
        "test_accuracy": "93.32%",
        "test_sens": "91.29%",
        "test_spec": "94.75%",
        "missed_test": "21 / 241",
        "temperature": 1.0
    }
}

def standardize_luminance(pil_img):
    """
    Converts image to single-channel grayscale luminance and replicates to 3 channels.
    Neutralizes web screenshot blue/green tints, chromatic aberrations, and PACS LUT variance.
    """
    gray = pil_img.convert("L")
    return Image.merge("RGB", (gray, gray, gray))

def letterbox_image(pil_img, target_size=(224, 224)):
    """
    Resizes image maintaining aspect ratio and pads remaining borders with black.
    Prevents bone distortion and artificial cortical warping.
    """
    target_w, target_h = target_size
    w, h = pil_img.size
    
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    
    resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    
    # Create black canvas
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))
    return canvas

def load_cached_model(arch_key):
    """Loads and caches a model onto the active GPU device."""
    if arch_key in LOADED_MODELS:
        return LOADED_MODELS[arch_key], GRADCAM_ENGINES[arch_key]
        
    meta = MODEL_METADATA[arch_key]
    ckpt_path = meta["checkpoint"]
    arch_type = meta.get("arch", arch_key)
    
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {ckpt_path}")
        
    checkpoint = torch.load(ckpt_path, map_location=DEVICE)
    
    if arch_type == "baseline_cnn":
        model = get_baseline_cnn()
    elif arch_type == "resnet50":
        model = get_transfer_model("resnet50", pretrained=False)
    elif arch_type == "efficientnet_b0":
        model = get_transfer_model("efficientnet_b0", pretrained=False)
    else:
        raise ValueError(f"Unknown architecture: {arch_type}")
        
    model.load_state_dict(checkpoint["state_dict"])
    model = model.to(DEVICE)
    model.eval()
    
    target_layer = get_target_layer_for_model(model, arch_type)
    gradcam = GradCAM(model, target_layer)
    
    LOADED_MODELS[arch_key] = model
    GRADCAM_ENGINES[arch_key] = gradcam
    print(f"Loaded and cached {arch_key} on {DEVICE}")
    return model, gradcam

def pil_to_base64(pil_img, format="JPEG"):
    buffered = io.BytesIO()
    pil_img.save(buffered, format=format, quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffered.getvalue()).decode("utf-8")

def numpy_to_base64(np_img):
    pil_img = Image.fromarray(np_img)
    return pil_to_base64(pil_img)

def get_sample_images():
    """Fetches sample test images from the test manifest."""
    proc_dir = PROJECT_ROOT / "data" / "processed"
    manifest_path = proc_dir / "multi_test_cached_manifest.csv"
    if not manifest_path.exists():
        manifest_path = proc_dir / "test_cached_manifest.csv"
    if not manifest_path.exists():
        manifest_path = proc_dir / "multi_test_manifest.csv"
    
    samples = []
    if manifest_path.exists():
        import pandas as pd
        df = pd.read_csv(manifest_path)
        fractures = df[df["label"] == 1].head(3)
        normals = df[df["label"] == 0].head(3)
        
        for idx, row in pd.concat([fractures, normals]).iterrows():
            img_p = row["cached_filepath"] if "cached_filepath" in row and Path(row["cached_filepath"]).exists() else row["filepath"]
            true_label = "FRACTURED" if row["label"] == 1 else "NORMAL"
            src = row.get("source", "Clinical")
            try:
                with Image.open(img_p) as img:
                    img_std = standardize_luminance(img)
                    img_boxed = letterbox_image(img_std, (224, 224))
                    b64 = pil_to_base64(img_boxed)
                    samples.append({
                        "id": f"sample_{idx}",
                        "title": f"Test Case #{idx+1} ({true_label} - {src})",
                        "true_label": true_label,
                        "image_base64": b64
                    })
            except Exception as e:
                continue
    return samples

class DiagnosticRequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(json.dumps(data).encode("utf-8"))
        
    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        
        if parsed.path == "/" or parsed.path == "/index.html":
            index_file = PROJECT_ROOT / "src" / "static" / "index.html"
            if index_file.exists():
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(index_file.read_bytes())
            else:
                self.send_error(404, "index.html not found")
                
        elif parsed.path == "/style.css":
            css_file = PROJECT_ROOT / "src" / "static" / "style.css"
            self.send_response(200)
            self.send_header("Content-Type", "text/css")
            self.end_headers()
            self.wfile.write(css_file.read_bytes())
            
        elif parsed.path == "/app.js":
            js_file = PROJECT_ROOT / "src" / "static" / "app.js"
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript")
            self.end_headers()
            self.wfile.write(js_file.read_bytes())
            
        elif parsed.path == "/api/models":
            serializable_models = {}
            for k, v in MODEL_METADATA.items():
                serializable_models[k] = {
                    k2: str(v2) if isinstance(v2, Path) else v2
                    for k2, v2 in v.items()
                }
            self._send_json({
                "device": str(DEVICE),
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                "models": serializable_models
            })
            
        elif parsed.path == "/api/samples":
            samples = get_sample_images()
            self._send_json({"samples": samples})
            
        else:
            self.send_error(404, "Endpoint not found")

    def do_POST(self):
        if self.path == "/api/predict":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)
                payload = json.loads(body.decode("utf-8"))
                
                # 1. Parse Image Base64
                img_data_str = payload.get("image_base64", "")
                if "," in img_data_str:
                    img_data_str = img_data_str.split(",")[1]
                    
                image_bytes = base64.b64decode(img_data_str)
                raw_pil = Image.open(io.BytesIO(image_bytes))
                std_pil = standardize_luminance(raw_pil)
                pil_img = letterbox_image(std_pil, target_size=(224, 224))
                raw_rgb = np.array(pil_img)
                
                # 2. Parse Model & Threshold
                arch = payload.get("model", "efficientnet_multisource_v3")
                if arch not in MODEL_METADATA:
                    arch = "efficientnet_multisource_v3"
                threshold = float(payload.get("threshold", 0.50))
                
                model, gradcam = load_cached_model(arch)
                
                # 3. Preprocess Tensor
                t0 = time.time()
                norm_img = (raw_rgb / 255.0 - np.array(IMAGENET_MEAN)) / np.array(IMAGENET_STD)
                input_tensor = torch.tensor(norm_img, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
                
                # 4. Forward Pass & Grad-CAM (with calibrated temperature scaling)
                temp = MODEL_METADATA.get(arch, {}).get("temperature", 1.0)
                cam, prob = gradcam.generate_cam(input_tensor, temperature=temp)
                latency_ms = (time.time() - t0) * 1000.0
                
                overlay, heatmap = overlay_cam_on_image(raw_rgb, cam, alpha=0.45)
                
                # 5. Clinical Classification
                is_fractured = prob >= threshold
                prediction = "FRACTURED" if is_fractured else "NORMAL"
                
                if prob >= 0.80:
                    risk_level = "CRITICAL / HIGH CONFIDENCE FRACTURE"
                    recommendation = "Definite cortical disruption identified. Urgent orthopedic evaluation and splinting recommended."
                elif prob >= threshold:
                    risk_level = "SUSPICIOUS / PROBABLE FRACTURE"
                    recommendation = "Suspicious radiopacity / cortical line irregularity detected. Secondary views or CT scan recommended."
                else:
                    risk_level = "NORMAL / NO FRACTURE DETECTED"
                    recommendation = "Intact bony alignment without gross displacement or cortical breach."
                    
                response_data = {
                    "prediction": prediction,
                    "probability": float(prob),
                    "probability_pct": f"{prob * 100:.2f}%",
                    "threshold_applied": threshold,
                    "risk_level": risk_level,
                    "recommendation": recommendation,
                    "latency_ms": f"{latency_ms:.1f} ms",
                    "architecture": MODEL_METADATA[arch]["name"],
                    "original_base64": pil_to_base64(pil_img),
                    "gradcam_heatmap_base64": numpy_to_base64(heatmap),
                    "gradcam_overlay_base64": numpy_to_base64(overlay)
                }
                
                self._send_json(response_data)
                
            except Exception as e:
                import traceback
                traceback.print_exc()
        else:
            self.send_error(404, "Endpoint not found")

def start_server(port=8000):
    # Pre-load champion model
    print(f"Pre-warming Champion Model (EfficientNet-B0 Multi-Source) on {DEVICE}...")
    load_cached_model("efficientnet_multisource_v3")
    
    server_address = ("", port)
    httpd = HTTPServer(server_address, DiagnosticRequestHandler)
    print(f"\n" + "=" * 70)
    print(f"  Fracture Detection AI Web Server running at: http://localhost:{port}")
    print(f"=" * 70 + "\n")
    httpd.serve_forever()

if __name__ == "__main__":
    start_server(port=8000)
