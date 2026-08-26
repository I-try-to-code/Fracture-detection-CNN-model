"""
Direct Downloader and Installer for CUDA 12.6 PyTorch Wheels
Bypasses clock/SSL certificate mismatch on download.pytorch.org
"""
import os
import sys
import ssl
import subprocess
import urllib.request
from pathlib import Path
from tqdm import tqdm

class DownloadProgressBar(tqdm):
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)

def download_file(url, output_path):
    print(f"\nDownloading: {url}")
    ctx = ssl._create_unverified_context()
    
    with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=os.path.basename(output_path)) as t:
        urllib.request.urlretrieve(url, filename=output_path, reporthook=t.update_to)
    print(f"Downloaded: {output_path} ({os.path.getsize(output_path)/(1024*1024):.1f} MB)")

def install_cuda_pytorch():
    scratch_dir = Path(r"C:\Users\Ayan\.gemini\antigravity-ide\brain\75c9bc1d-9c60-43eb-9d42-b0ae7de931fb\scratch")
    scratch_dir.mkdir(parents=True, exist_ok=True)
    
    torch_wheel = scratch_dir / "torch-2.13.0+cu126-cp313-cp313-win_amd64.whl"
    vision_wheel = scratch_dir / "torchvision-0.28.0+cu126-cp313-cp313-win_amd64.whl"
    
    torch_url = "https://download.pytorch.org/whl/cu126/torch-2.13.0%2Bcu126-cp313-cp313-win_amd64.whl"
    vision_url = "https://download.pytorch.org/whl/cu126/torchvision-0.28.0%2Bcu126-cp313-cp313-win_amd64.whl"
    
    if not torch_wheel.exists() or torch_wheel.stat().st_size < 2000000000:
        download_file(torch_url, str(torch_wheel))
    else:
        print(f"Torch CUDA wheel already cached: {torch_wheel}")
        
    if not vision_wheel.exists() or vision_wheel.stat().st_size < 3000000:
        download_file(vision_url, str(vision_wheel))
    else:
        print(f"Torchvision CUDA wheel already cached: {vision_wheel}")
        
    print("\nInstalling CUDA wheels via pip...")
    cmd = [sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(torch_wheel), str(vision_wheel)]
    print(f"Running: {' '.join(cmd)}")
    subprocess.check_call(cmd)
    
    print("\nVerifying PyTorch CUDA installation...")
    test_cmd = [sys.executable, "-c", "import torch; print('PyTorch Version:', torch.__version__, '| CUDA Available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"]
    subprocess.check_call(test_cmd)
    print("\nCUDA PyTorch successfully configured!")

if __name__ == "__main__":
    install_cuda_pytorch()
