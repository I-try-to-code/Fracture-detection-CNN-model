"""
Data Exploration & Integrity Audit Script for Fracture Detection
"""
import os
import hashlib
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd

def compute_image_hash(filepath):
    """Compute MD5 hash of image content to detect exact duplicate leakage."""
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def audit_dataset(data_dir):
    data_path = Path(data_dir)
    print("=" * 70)
    print("      FRACTURE DETECTION DATASET AUDIT & INTEGRITY REPORT      ")
    print("=" * 70)
    
    splits = ["train", "val", "test"]
    stats = []
    hashes = {"train": {}, "val": {}, "test": {}}
    sizes = []
    channels_count = {}
    
    for split in splits:
        split_dir = data_path / split
        if not split_dir.exists():
            continue
            
        categories = ["fractured", "not fractured"]
        split_total = 0
        split_fractured = 0
        split_normal = 0
        
        for cat in categories:
            cat_dir = split_dir / cat
            if not cat_dir.exists():
                continue
            images = list(cat_dir.glob("*.*"))
            count = len(images)
            split_total += count
            if cat == "fractured":
                split_fractured += count
            else:
                split_normal += count
                
            for img_p in images:
                try:
                    img_hash = compute_image_hash(img_p)
                    hashes[split][img_hash] = img_p
                    with Image.open(img_p) as img:
                        sizes.append(img.size) # (width, height)
                        mode = img.mode
                        channels_count[mode] = channels_count.get(mode, 0) + 1
                except Exception as e:
                    print(f"[Corrupt image detected]: {img_p} - {e}")
                    
        stats.append({
            "Split": split,
            "Total Images": split_total,
            "Fractured (Class 1)": split_fractured,
            "Normal (Class 0)": split_normal,
            "Fracture Ratio (%)": round((split_fractured / split_total * 100) if split_total > 0 else 0, 2)
        })
        
    df_stats = pd.DataFrame(stats)
    print("\n1. CLASS DISTRIBUTION ACROSS SPLITS:")
    print(df_stats.to_string(index=False))
    
    # Image dimension stats
    widths = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]
    print("\n2. IMAGE DIMENSION STATISTICS:")
    print(f"   Total Valid Images: {len(sizes)}")
    print(f"   Width  - Min: {min(widths)}, Max: {max(widths)}, Mean: {np.mean(widths):.1f}")
    print(f"   Height - Min: {min(heights)}, Max: {max(heights)}, Mean: {np.mean(heights):.1f}")
    print(f"   Image Modes/Channels: {channels_count}")
    
    # 3. Data Leakage (Exact duplicate hash cross-check)
    print("\n3. DATA LEAKAGE CHECK (Exact Image Duplicates via MD5):")
    train_val_leak = set(hashes["train"].keys()) & set(hashes["val"].keys())
    train_test_leak = set(hashes["train"].keys()) & set(hashes["test"].keys())
    val_test_leak = set(hashes["val"].keys()) & set(hashes["test"].keys())
    
    print(f"   Train <-> Val duplicates: {len(train_val_leak)} (out of {len(hashes['val'])} val images)")
    print(f"   Train <-> Test duplicates: {len(train_test_leak)} (out of {len(hashes['test'])} test images)")
    print(f"   Val <-> Test duplicates: {len(val_test_leak)}")
    
    if len(train_val_leak) > 0 or len(train_test_leak) > 0:
        print("\n   [WARNING] CRITICAL DATA LEAKAGE DETECTED in default dataset splits!")
        print("   The Kaggle dataset contains duplicates across train/val/test.")
        print("   Action required: Deduplicate all unique images and create a clean Stratified split.")
    else:
        print("   [OK] No exact duplicate image leakage found across splits.")
        
    print("=" * 70)
    return df_stats, hashes

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    audit_dataset(project_root / "data" / "raw")
