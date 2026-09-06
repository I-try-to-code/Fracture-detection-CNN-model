"""
Multi-Source Dataset Ingestion, Deduplication, and Stratified Splitting
Merges the original Bone Fracture Multi-Region X-ray dataset with FracAtlas
to form a robust, domain-generalized multi-center clinical corpus.
"""
import os
import json
import hashlib
from pathlib import Path
from PIL import Image
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent

def compute_image_hash(filepath):
    hasher = hashlib.md5()
    with open(filepath, 'rb') as f:
        buf = f.read(65536)
        while len(buf) > 0:
            hasher.update(buf)
            buf = f.read(65536)
    return hasher.hexdigest()

def find_fracatlas_dir():
    # Check default kagglehub cache directory
    cache_root = Path.home() / ".cache" / "kagglehub" / "datasets" / "mahmudulhasantasin" / "fracatlas-original-dataset"
    if cache_root.exists():
        # Find deepest directory containing images
        for version_dir in cache_root.glob("*"):
            if (version_dir / "FracAtlas").exists():
                return version_dir / "FracAtlas"
            if (version_dir / "images").exists():
                return version_dir
            for sub in version_dir.rglob("Fractured"):
                return sub.parent.parent
    # Fallback to data/raw/FracAtlas if manually copied
    local_frac = PROJECT_ROOT / "data" / "raw" / "FracAtlas"
    if local_frac.exists():
        return local_frac
    return None

def build_multi_dataset(raw_dir=None, processed_dir=None, seed=42, val_size=0.15, test_size=0.15):
    raw_path = Path(raw_dir) if raw_dir else (PROJECT_ROOT / "data" / "raw")
    proc_path = Path(processed_dir) if processed_dir else (PROJECT_ROOT / "data" / "processed")
    proc_path.mkdir(parents=True, exist_ok=True)
    
    print("=" * 75)
    print("      MULTI-SOURCE CLINICAL DATASET INGESTION & DEDUPLICATION      ")
    print("=" * 75)
    
    all_records = []
    seen_hashes = {}
    duplicates_dropped = 0
    
    # -------------------------------------------------------------
    # 1. Ingest Source 1: Original Bone Fracture Multi-Region X-ray
    # -------------------------------------------------------------
    print("\n[1/3] Ingesting Source 1: Bone Fracture Multi-Region X-ray...")
    src1_count = 0
    for split_dir in raw_path.iterdir():
        if not split_dir.is_dir() or split_dir.name.lower() in ["fracatlas", "cached_224", "cached_multi_224"]:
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
                
            for img_p in cat_dir.glob("*.*"):
                if img_p.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]:
                    continue
                try:
                    img_hash = compute_image_hash(img_p)
                    if img_hash in seen_hashes:
                        duplicates_dropped += 1
                        continue
                    seen_hashes[img_hash] = img_p
                    
                    with Image.open(img_p) as img:
                        w, h = img.size
                        mode = img.mode
                        
                    all_records.append({
                        "filepath": str(img_p.resolve()),
                        "source": "Kaggle_MultiRegion",
                        "hash": img_hash,
                        "label": label,
                        "label_name": label_name,
                        "width": w,
                        "height": h,
                        "channels": mode
                    })
                    src1_count += 1
                except Exception as e:
                    print(f"Skipping corrupted file {img_p}: {e}")
                    
    print(f"   [OK] Ingested {src1_count} unique images from Source 1.")
    
    # -------------------------------------------------------------
    # 2. Ingest Source 2: FracAtlas Multi-Hospital Radiographs
    # -------------------------------------------------------------
    print("\n[2/3] Ingesting Source 2: FracAtlas Dataset...")
    fracatlas_dir = find_fracatlas_dir()
    src2_count = 0
    
    if fracatlas_dir and fracatlas_dir.exists():
        print(f"   Found FracAtlas at: {fracatlas_dir}")
        # Search for Fractured and Non_fractured folders
        images_root = fracatlas_dir / "images" if (fracatlas_dir / "images").exists() else fracatlas_dir
        
        for root, dirs, files in os.walk(images_root):
            for file in files:
                p = Path(root) / file
                if p.suffix.lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".tif"]:
                    continue
                    
                path_str = str(p).lower()
                if "fractured" in path_str and "non" not in path_str and "not" not in path_str:
                    label = 1
                    label_name = "fractured"
                elif "non_fractured" in path_str or "not fractured" in path_str or "normal" in path_str:
                    label = 0
                    label_name = "normal"
                else:
                    continue
                    
                try:
                    img_hash = compute_image_hash(p)
                    if img_hash in seen_hashes:
                        duplicates_dropped += 1
                        continue
                    seen_hashes[img_hash] = p
                    
                    with Image.open(p) as img:
                        w, h = img.size
                        mode = img.mode
                        
                    all_records.append({
                        "filepath": str(p.resolve()),
                        "source": "FracAtlas",
                        "hash": img_hash,
                        "label": label,
                        "label_name": label_name,
                        "width": w,
                        "height": h,
                        "channels": mode
                    })
                    src2_count += 1
                except Exception as e:
                    continue
        print(f"   [OK] Ingested {src2_count} unique images from Source 2 (FracAtlas).")
    else:
        print("   [WARNING] FracAtlas directory not found. Proceeding with Source 1 only.")
        
    df_all = pd.DataFrame(all_records)
    print(f"\n[3/3] Deduplication & Dataset Synthesis Summary:")
    print(f"   Total combined unique images: {len(df_all)}")
    print(f"   Total cross-source duplicates dropped: {duplicates_dropped}")
    print(f"   Source breakdown:\n{df_all['source'].value_counts().to_string()}")
    print(f"   Class distribution:\n{df_all['label_name'].value_counts(normalize=True).mul(100).round(2).to_string()}%")
    
    # -------------------------------------------------------------
    # 3. Stratified Multi-Source Train / Val / Test Split
    # -------------------------------------------------------------
    # Stratify by combined (source + label) to ensure balanced representation
    df_all["strat_key"] = df_all["source"] + "_" + df_all["label"].astype(str)
    
    train_val_df, test_df = train_test_split(
        df_all,
        test_size=test_size,
        random_state=seed,
        stratify=df_all["strat_key"]
    )
    
    relative_val_size = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val_size,
        random_state=seed,
        stratify=train_val_df["strat_key"]
    )
    
    # Drop temporary strat key
    for d in [train_df, val_df, test_df, df_all]:
        d.drop(columns=["strat_key"], inplace=True)
        
    print(f"\nStratified Multi-Source Split Summary (Seed={seed}):")
    print(f"   Train set: {len(train_df)} images ({len(train_df)/len(df_all)*100:.1f}%) | "
          f"Fractures: {train_df['label'].sum()} ({train_df['label'].mean()*100:.2f}%)")
    print(f"   Val set:   {len(val_df)} images ({len(val_df)/len(df_all)*100:.1f}%) | "
          f"Fractures: {val_df['label'].sum()} ({val_df['label'].mean()*100:.2f}%)")
    print(f"   Test set:  {len(test_df)} images ({len(test_df)/len(df_all)*100:.1f}%) | "
          f"Fractures: {test_df['label'].sum()} ({test_df['label'].mean()*100:.2f}%)")
          
    # Leakage verification
    assert len(set(train_df["hash"]) & set(val_df["hash"])) == 0, "Leakage train/val!"
    assert len(set(train_df["hash"]) & set(test_df["hash"])) == 0, "Leakage train/test!"
    assert len(set(val_df["hash"]) & set(test_df["hash"])) == 0, "Leakage val/test!"
    print("\n   [VERIFIED] Zero data leakage across multi-source partitions.")
    
    # Save manifests
    train_df.to_csv(proc_path / "multi_train_manifest.csv", index=False)
    val_df.to_csv(proc_path / "multi_val_manifest.csv", index=False)
    test_df.to_csv(proc_path / "multi_test_manifest.csv", index=False)
    df_all.to_csv(proc_path / "multi_master_manifest.csv", index=False)
    
    summary = {
        "random_seed": seed,
        "total_unique_images": len(df_all),
        "duplicates_removed": duplicates_dropped,
        "sources": df_all["source"].value_counts().to_dict(),
        "splits": {
            "train": {"total": len(train_df), "fractured": int(train_df["label"].sum()), "normal": int((train_df["label"]==0).sum())},
            "val": {"total": len(val_df), "fractured": int(val_df["label"].sum()), "normal": int((val_df["label"]==0).sum())},
            "test": {"total": len(test_df), "fractured": int(test_df["label"].sum()), "normal": int((test_df["label"]==0).sum())}
        }
    }
    
    with open(proc_path / "multi_dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"\nMulti-Source manifests saved to: {proc_path}")
    print("=" * 75)
    return summary

if __name__ == "__main__":
    build_multi_dataset()
