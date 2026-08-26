"""
PyTorch Dataset and DataLoader Pipeline for Fracture Detection
"""
from pathlib import Path
from PIL import Image
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Standard ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

def get_transforms(image_size=224, is_train=True):
    """
    Returns standard transforms for training or evaluation.
    For baseline CNN, we start with deterministic resizing and normalization.
    Data augmentations will be added systematically in Phase 6.
    """
    if is_train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        ])

class FractureDataset(Dataset):
    """
    Custom PyTorch Dataset for loading X-ray images from a CSV manifest.
    """
    def __init__(self, manifest_path, transform=None):
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest file not found at: {self.manifest_path}")
            
        self.df = pd.read_csv(self.manifest_path)
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["filepath"]
        label = float(row["label"]) # Float for BCEWithLogitsLoss
        
        # Always convert to 3-channel RGB for cross-model architecture compatibility
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            
        if self.transform:
            image_tensor = self.transform(img)
        else:
            image_tensor = transforms.ToTensor()(img)
            
        label_tensor = torch.tensor([label], dtype=torch.float32)
        return image_tensor, label_tensor

def get_dataloaders(processed_dir, batch_size=32, num_workers=2, image_size=224):
    """
    Constructs train, validation, and test PyTorch DataLoaders.
    """
    proc_path = Path(processed_dir)
    
    train_dataset = FractureDataset(
        manifest_path=proc_path / "train_manifest.csv",
        transform=get_transforms(image_size=image_size, is_train=True)
    )
    val_dataset = FractureDataset(
        manifest_path=proc_path / "val_manifest.csv",
        transform=get_transforms(image_size=image_size, is_train=False)
    )
    test_dataset = FractureDataset(
        manifest_path=proc_path / "test_manifest.csv",
        transform=get_transforms(image_size=image_size, is_train=False)
    )
    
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
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    proc_dir = project_root / "data" / "processed"
    
    print("Testing FractureDataset and DataLoader initialization...")
    train_loader, val_loader, test_loader = get_dataloaders(proc_dir, batch_size=16, num_workers=0)
    
    images, labels = next(iter(train_loader))
    print(f"Batch loaded successfully!")
    print(f"Images batch tensor shape: {images.shape} (Expected: [16, 3, 224, 224])")
    print(f"Labels batch tensor shape: {labels.shape} (Expected: [16, 1])")
    print(f"Image tensor min: {images.min().item():.2f}, max: {images.max().item():.2f}, dtype: {images.dtype}")
    print(f"Sample labels: {labels.squeeze().tolist()[:8]}")
