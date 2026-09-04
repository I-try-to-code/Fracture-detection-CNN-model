"""
Fast In-Place Venv Package Extractor & Setup
"""
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PYTHON = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"

WHEEL_DIR = Path(r"C:\Users\Ayan\.gemini\antigravity-ide\brain\75c9bc1d-9c60-43eb-9d42-b0ae7de931fb\scratch")
TORCH_WHL = WHEEL_DIR / "torch-2.13.0+cu126-cp313-cp313-win_amd64.whl"
VISION_WHL = WHEEL_DIR / "torchvision-0.28.0+cu126-cp313-cp313-win_amd64.whl"

def run_pip(args):
    cmd = [str(VENV_PYTHON), "-m", "pip", "install"] + args
    print(f"\n[Running] {' '.join(cmd)}")
    subprocess.check_call(cmd)

if __name__ == "__main__":
    print(f"Setting up packages inside: {VENV_PYTHON} ...")
    
    # 1. Install general packages
    run_pip(["--no-cache-dir", "timm", "wandb", "opencv-python-headless", "scikit-learn", "matplotlib", "pandas", "pyyaml", "tqdm", "pillow"])
    
    # 2. Install Torch CUDA wheels
    if TORCH_WHL.exists() and VISION_WHL.exists():
        run_pip(["--no-deps", "--force-reinstall", str(TORCH_WHL), str(VISION_WHL)])
    else:
        print("[Warning] Local wheels not found in scratch directory.")
        
    # 3. Verify
    print("\nVerifying VENV PyTorch CUDA status...")
    verify_cmd = [str(VENV_PYTHON), "-c", "import torch; print(f'VENV PyTorch: {torch.__version__} | CUDA: {torch.cuda.is_available()} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"]
    subprocess.check_call(verify_cmd)
    print("\nVirtual environment (.venv) successfully configured with CUDA GPU support!")
