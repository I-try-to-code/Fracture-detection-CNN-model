"""
High-Speed Dataset Pre-caching and Resizing Utility
Downsamples raw high-resolution radiographs to 224x224 once, eliminating I/O bottlenecks.
"""
from pathlib import Path
from PIL import Image, ImageFile
from tqdm import tqdm
import pandas as pd

ImageFile.LOAD_TRUNCATED_IMAGES = True

def letterbox_image(pil_img, target_size=(224, 224)):
    target_w, target_h = target_size
    w, h = pil_img.size
    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = pil_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas.paste(resized, (pad_left, pad_top))
    return canvas

def standardize_luminance(pil_img):
    """
    Converts image to single-channel grayscale luminance and replicates to 3 channels.
    Neutralizes web screenshot blue/green tints, chromatic aberrations, and PACS LUT variance.
    """
    gray = pil_img.convert("L")
    return Image.merge("RGB", (gray, gray, gray))

def precache_resized_images(processed_dir, target_size=(224, 224), prefix=""):
    proc_path = Path(processed_dir)
    cache_folder_name = f"cached_{prefix}224" if prefix else "cached_224"
    cached_img_dir = proc_path / cache_folder_name
    cached_img_dir.mkdir(parents=True, exist_ok=True)
    
    prefix_str = f"{prefix}_" if prefix and not prefix.endswith("_") else prefix
    print("=" * 70)
    print(f"   PRE-RESIZING & CACHING RADIOGRAPHS ({prefix_str.upper()}ASPECT-PRESERVING + LUMINANCE)   ")
    print("=" * 70)
    
    for split in ["train", "val", "test"]:
        manifest_file = proc_path / f"{prefix_str}{split}_manifest.csv"
        if not manifest_file.exists():
            continue
            
        df = pd.read_csv(manifest_file)
        new_cached_paths = []
        
        split_cache_dir = cached_img_dir / split
        split_cache_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\nProcessing {split} set ({len(df)} images)...")
        for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Caching {split}"):
            src_path = Path(row["filepath"])
            dest_path = split_cache_dir / f"{row['hash']}.jpg"
            
            try:
                with Image.open(src_path) as img:
                    img_std = standardize_luminance(img)
                    img_letterboxed = letterbox_image(img_std, target_size=target_size)
                    img_letterboxed.save(dest_path, "JPEG", quality=95)
            except Exception as e:
                print(f"Error caching {src_path}: {e}")
                dest_path = src_path
                
            new_cached_paths.append(str(dest_path.resolve()))
            
        df["cached_filepath"] = new_cached_paths
        cached_manifest = proc_path / f"{prefix_str}{split}_cached_manifest.csv"
        df.to_csv(cached_manifest, index=False)
        print(f"Saved cached manifest: {cached_manifest}")
        
    print("\n" + "=" * 70)
    print(f"All images cached to {cached_img_dir}. Preprocessing complete!")
    print("=" * 70)

if __name__ == "__main__":
    import sys
    project_root = Path(__file__).resolve().parent.parent
    prefix = sys.argv[1] if len(sys.argv) > 1 else ""
    precache_resized_images(project_root / "data" / "processed", prefix=prefix)
