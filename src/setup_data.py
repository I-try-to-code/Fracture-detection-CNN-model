"""
Set up and verify dataset directory in data/raw/
"""
import shutil
from pathlib import Path

def setup_raw_data():
    cache_src = Path(r"C:\Users\Ayan\.cache\kagglehub\datasets\bmadushanirodrigo\fracture-multi-region-x-ray-data\versions\2\Bone_Fracture_Binary_Classification\Bone_Fracture_Binary_Classification")
    project_root = Path(__file__).resolve().parent.parent
    dest = project_root / "data" / "raw"
    
    for split in ["train", "val", "test"]:
        src_split = cache_src / split
        dest_split = dest / split
        if src_split.exists() and not dest_split.exists():
            print(f"Copying {split} set to {dest_split}...")
            shutil.copytree(src_split, dest_split)
            print(f"Copied {split} successfully.")
        elif dest_split.exists():
            print(f"{split} already exists in {dest_split}.")
            
    print("\nDataset setup complete.")

if __name__ == "__main__":
    setup_raw_data()
