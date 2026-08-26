"""
Data Deduplication, Stratification, and Manifest Generation Pipeline
"""
import os
import json
import hashlib
from pathlib import Path
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split

def compute_image_hash(filepath):
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def create_leak_free_splits(raw_dir, processed_dir, seed=42, val_size=0.15, test_size=0.15):
    raw_path = Path(raw_dir)
    processed_path = Path(processed_dir)
    processed_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 70)
    print("       CREATING LEAK-FREE STRATIFIED DATASET SPLITS           ")
    print("=" * 70)
    
    # 1. Collect all images across all folders
    all_images = []
    seen_hashes = {}
    duplicates_count = 0
    
    for split_dir in raw_path.iterdir():
        if not split_dir.is_dir():
            continue
        for cat_dir in split_dir.iterdir():
            if not cat_dir.is_dir():
                continue
            
            cat_name = cat_dir.name.lower()
            if "fracture" in cat_name and "not" not in cat_name:
                label = 1
                label_name = "fractured"
            else:
                label = 0
                label_name = "normal"
                
            for img_path in cat_dir.glob("*.*"):
                try:
                    img_hash = compute_image_hash(img_path)
                    if img_hash in seen_hashes:
                        duplicates_count += 1
                        continue # Deduplicate!
                    seen_hashes[img_hash] = img_path
                    
                    with Image.open(img_path) as img:
                        w, h = img.size
                        mode = img.mode
                        
                    # Save relative path from project root
                    all_images.append({
                        "filepath": str(img_path.resolve()),
                        "hash": img_hash,
                        "label": label,
                        "label_name": label_name,
                        "width": w,
                        "height": h,
                        "channels": mode
                    })
                except Exception as e:
                    print(f"Skipping corrupted file {img_path}: {e}")
                    
    df_unique = pd.DataFrame(all_images)
    print(f"\n1. Deduplication summary:")
    print(f"   Total raw images found: {len(all_images) + duplicates_count}")
    print(f"   Duplicate images dropped: {duplicates_count}")
    print(f"   Unique images retained: {len(df_unique)}")
    
    print(f"\n2. Unique class distribution:")
    print(df_unique["label_name"].value_counts(normalize=True).mul(100).round(2).to_string())
    
    # 2. Stratified train/val/test split
    # First split off test set
    train_val_df, test_df = train_test_split(
        df_unique,
        test_size=test_size,
        random_state=seed,
        stratify=df_unique["label"]
    )
    
    # Then split train and val from train_val
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_df["label"]
    )
    
    print(f"\n3. Stratified Split Sizes (Seed={seed}):")
    print(f"   Train set: {len(train_df)} images ({len(train_df)/len(df_unique)*100:.1f}%) | "
          f"Fractures: {train_df['label'].sum()} ({train_df['label'].mean()*100:.2f}%)")
    print(f"   Val set:   {len(val_df)} images ({len(val_df)/len(df_unique)*100:.1f}%) | "
          f"Fractures: {val_df['label'].sum()} ({val_df['label'].mean()*100:.2f}%)")
    print(f"   Test set:  {len(test_df)} images ({len(test_df)/len(df_unique)*100:.1f}%) | "
          f"Fractures: {test_df['label'].sum()} ({test_df['label'].mean()*100:.2f}%)")
    
    # Verify zero overlap
    train_hashes = set(train_df["hash"])
    val_hashes = set(val_df["hash"])
    test_hashes = set(test_df["hash"])
    assert len(train_hashes & val_hashes) == 0, "Leakage in train/val!"
    assert len(train_hashes & test_hashes) == 0, "Leakage in train/test!"
    assert len(val_hashes & test_hashes) == 0, "Leakage in val/test!"
    print("\n   [VERIFIED] Zero data leakage across train, val, and test partitions.")
    
    # 4. Save CSV manifests
    train_df.to_csv(processed_path / "train_manifest.csv", index=False)
    val_df.to_csv(processed_path / "val_manifest.csv", index=False)
    test_df.to_csv(processed_path / "test_manifest.csv", index=False)
    df_unique.to_csv(processed_path / "master_manifest.csv", index=False)
    
    summary = {
        "random_seed": seed,
        "total_unique_images": len(df_unique),
        "duplicates_removed": duplicates_count,
        "splits": {
            "train": {"total": len(train_df), "fractured": int(train_df["label"].sum()), "normal": int((train_df["label"]==0).sum())},
            "val": {"total": len(val_df), "fractured": int(val_df["label"].sum()), "normal": int((val_df["label"]==0).sum())},
            "test": {"total": len(test_df), "fractured": int(test_df["label"].sum()), "normal": int((test_df["label"]==0).sum())}
        }
    }
    
    with open(processed_path / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"\nManifests saved to: {processed_path}")
    print("=" * 70)
    return summary

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    create_leak_free_splits(
        raw_dir=project_root / "data" / "raw",
        processed_dir=project_root / "data" / "processed"
    )
