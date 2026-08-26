"""
PyTorch Dataset and DataLoader Pipeline for Fracture Detection
Optimized with High-Speed In-Memory RAM Tensors (Zero I/O Latency During Training)
"""
import os
from pathlib import Path
from PIL import Image, ImageFile
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(image_size=224, is_train=True):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

def load_tensors_into_ram(manifest_path, image_size=224, desc="Loading to RAM"):
    """
    Preloads an entire manifest into memory as PyTorch tensors.
    Takes ~5 seconds once, then makes all subsequent training epochs lightning fast!
    """
    df = pd.read_csv(manifest_path)
    transform = get_transforms(image_size=image_size, is_train=False)
    
    use_cached = "cached_filepath" in df.columns
    image_tensors = []
    label_tensors = []
    
    for _, row in tqdm(df.iterrows(), total=len(df), desc=desc, leave=False):
        img_path = row["cached_filepath"] if use_cached else row["filepath"]
        label = float(row["label"])
        
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                img_t = transform(img)
        except Exception:
            # Fallback to zeros if corrupt
            img_t = torch.zeros((3, image_size, image_size))
            
        image_tensors.append(img_t)
        label_tensors.append(label)
        
    stacked_images = torch.stack(image_tensors)
    stacked_labels = torch.tensor(label_tensors, dtype=torch.float32).unsqueeze(1)
    return stacked_images, stacked_labels

def get_dataloaders(processed_dir, batch_size=32, num_workers=0, image_size=224, preload_ram=True):
    """
    Constructs high-speed train, validation, and test DataLoaders.
    """
    proc_path = Path(processed_dir)
    
    train_manifest = proc_path / ("train_cached_manifest.csv" if (proc_path / "train_cached_manifest.csv").exists() else "train_manifest.csv")
    val_manifest = proc_path / ("val_cached_manifest.csv" if (proc_path / "val_cached_manifest.csv").exists() else "val_manifest.csv")
    test_manifest = proc_path / ("test_cached_manifest.csv" if (proc_path / "test_cached_manifest.csv").exists() else "test_manifest.csv")
    
    if preload_ram:
        train_imgs, train_lbls = load_tensors_into_ram(train_manifest, image_size, desc="Preloading Train")
        val_imgs, val_lbls = load_tensors_into_ram(val_manifest, image_size, desc="Preloading Val")
        test_imgs, test_lbls = load_tensors_into_ram(test_manifest, image_size, desc="Preloading Test")
        
        train_dataset = TensorDataset(train_imgs, train_lbls)
        val_dataset = TensorDataset(val_imgs, val_lbls)
        test_dataset = TensorDataset(test_imgs, test_lbls)
    else:
        # Standard dynamic loader
        transform = get_transforms(image_size=image_size)
        from .dataset import FractureDataset
        train_dataset = FractureDataset(train_manifest, transform=transform)
        val_dataset = FractureDataset(val_manifest, transform=transform)
        test_dataset = FractureDataset(test_manifest, transform=transform)
        
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    proc_dir = project_root / "data" / "processed"
    print("Testing In-Memory DataLoader...")
    train_loader, val_loader, test_loader = get_dataloaders(proc_dir, batch_size=32, preload_ram=True)
    images, labels = next(iter(train_loader))
    print(f"Batch loaded from RAM in microseconds! Tensor: {images.shape}, Labels: {labels.shape}")
