"""
Resilient Dataset Downloader for Bone Fracture Multi-Region X-Ray Data
"""
import time
import os
import kagglehub
from pathlib import Path

def download_with_retry(dataset_handle="bmadushanirodrigo/fracture-multi-region-x-ray-data", max_retries=3):
    print("=" * 60)
    print(f"Downloading dataset: {dataset_handle}")
    print("=" * 60)
    
    for attempt in range(1, max_retries + 1):
        try:
            print(f"\n[Attempt {attempt}/{max_retries}] Starting download via kagglehub...")
            path = kagglehub.dataset_download(dataset_handle)
            print(f"\n[Success] Dataset successfully downloaded to: {path}")
            
            # Inspect structure
            print("\nDataset Structure:")
            for root, dirs, files in os.walk(path):
                rel_path = os.path.relpath(root, path)
                if rel_path == ".":
                    continue
                num_files = len(files)
                level = rel_path.count(os.sep)
                indent = "  " * level
                print(f"{indent}📁 {os.path.basename(root)} ({num_files} files)")
                
            return path
        except Exception as e:
            print(f"\n[Error on attempt {attempt}]: {e}")
            if attempt < max_retries:
                wait_s = 5 * attempt
                print(f"Waiting {wait_s}s before retrying...")
                time.sleep(wait_s)
            else:
                raise e

if __name__ == "__main__":
    download_with_retry()
