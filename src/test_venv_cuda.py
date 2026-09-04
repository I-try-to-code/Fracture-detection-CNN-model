import torch
import torchvision
import timm
import wandb
import sklearn
import cv2

print("=" * 60)
print(f"Python Virtual Environment: .venv")
print(f"PyTorch Version:           {torch.__version__}")
print(f"Torchvision Version:       {torchvision.__version__}")
print(f"TIMM Version:              {timm.__version__}")
print(f"CUDA Available:            {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device:                {torch.cuda.get_device_name(0)}")
    print(f"CUDA Device Capability:    {torch.cuda.get_device_capability(0)}")
print("=" * 60)
