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
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.25, contrast=0.25),
            transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.85, 1.15), shear=8),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value=0)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

class FastAugmentedMemoryDataset(Dataset):
    """
    Stores raw images in RAM and applies random on-the-fly data augmentations per batch.
    Zero disk latency + 100% infinite dynamic data augmentation!
    """
    def __init__(self, manifest_path, transform=None):
        self.df = pd.read_csv(manifest_path)
        self.transform = transform
        use_cached = "cached_filepath" in self.df.columns
        
        self.images = []
        self.labels = []
        
        for _, row in tqdm(self.df.iterrows(), total=len(self.df), desc="Caching Train Images to RAM", leave=False):
            img_path = row["cached_filepath"] if use_cached else row["filepath"]
            label = float(row["label"])
            try:
                with Image.open(img_path) as img:
                    self.images.append(img.convert("RGB"))
            except Exception:
                self.images.append(Image.new("RGB", (224, 224), (0, 0, 0)))
            self.labels.append(label)
            
    def __len__(self):
        return len(self.images)
        
    def __getitem__(self, idx):
        img = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            img_t = self.transform(img)
        else:
            img_t = transforms.ToTensor()(img)
            
        return img_t, torch.tensor([label], dtype=torch.float32)

class FractureDataset(Dataset):
    """
    Dynamic Dataset that loads images from disk on-the-fly.
    """
    def __init__(self, manifest_path, transform=None):
        self.df = pd.read_csv(manifest_path)
        self.transform = transform
        self.use_cached = "cached_filepath" in self.df.columns
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["cached_filepath"] if self.use_cached else row["filepath"]
        label = float(row["label"])
        
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
        except Exception:
            img = Image.new("RGB", (224, 224), (0, 0, 0))
            
        if self.transform:
            img_tensor = self.transform(img)
        else:
            img_tensor = transforms.ToTensor()(img)
            
        label_tensor = torch.tensor([label], dtype=torch.float32)
        return img_tensor, label_tensor

def load_tensors_into_ram(manifest_path, image_size=224, desc="Loading to RAM"):
    """
    Preloads validation or test manifest into memory for fast evaluation.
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
            img_t = torch.zeros((3, image_size, image_size))
            
        image_tensors.append(img_t)
        label_tensors.append(label)
        
    stacked_images = torch.stack(image_tensors)
    stacked_labels = torch.tensor(label_tensors, dtype=torch.float32).unsqueeze(1)
    return stacked_images, stacked_labels

def get_dataloaders(processed_dir, batch_size=32, num_workers=0, image_size=224, dynamic_train=True, prefix=""):
    """
    Constructs train (dynamic augmented), validation, and test DataLoaders.
    Supports prefix for multi-source datasets (e.g. prefix="multi").
    """
    proc_path = Path(processed_dir)
    prefix_str = f"{prefix}_" if prefix and not prefix.endswith("_") else prefix
    
    train_manifest = proc_path / (f"{prefix_str}train_cached_manifest.csv" if (proc_path / f"{prefix_str}train_cached_manifest.csv").exists() else f"{prefix_str}train_manifest.csv")
    val_manifest = proc_path / (f"{prefix_str}val_cached_manifest.csv" if (proc_path / f"{prefix_str}val_cached_manifest.csv").exists() else f"{prefix_str}val_manifest.csv")
    test_manifest = proc_path / (f"{prefix_str}test_cached_manifest.csv" if (proc_path / f"{prefix_str}test_cached_manifest.csv").exists() else f"{prefix_str}test_manifest.csv")
    
    if dynamic_train:
        train_transform = get_transforms(image_size=image_size, is_train=True)
        train_dataset = FastAugmentedMemoryDataset(train_manifest, transform=train_transform)
    else:
        train_imgs, train_lbls = load_tensors_into_ram(train_manifest, image_size, desc=f"Preloading {prefix_str}Train")
        train_dataset = TensorDataset(train_imgs, train_lbls)
        
    # Validation and test are preloaded in RAM for speed
    val_imgs, val_lbls = load_tensors_into_ram(val_manifest, image_size, desc=f"Preloading {prefix_str}Val")
    test_imgs, test_lbls = load_tensors_into_ram(test_manifest, image_size, desc=f"Preloading {prefix_str}Test")
    
    val_dataset = TensorDataset(val_imgs, val_lbls)
    test_dataset = TensorDataset(test_imgs, test_lbls)
        
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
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
