import os
import sys
import random
import argparse
from glob import glob

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

IMG_DIR = os.path.join(parent_dir, "data/test_frames")
SPLITS_DIR = os.path.join(parent_dir, "splits")

SEED = 42
VAL_RATIO = 0.80
TEST_RATIO = 0.20

def main():
    parser = argparse.ArgumentParser(description="Generate deterministic val/test splits.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing split files.")
    args = parser.parse_args()
    
    os.makedirs(SPLITS_DIR, exist_ok=True)
    
    val_path = os.path.join(SPLITS_DIR, "val.txt")
    test_path = os.path.join(SPLITS_DIR, "test.txt")
    
    # check if splits already exist
    if (os.path.exists(val_path) or os.path.exists(test_path)) and not args.force:
        print("split files already exist - use --force to overwrite")
        sys.exit(1)
    
    # Get image list using the same mechanism as the repo
    img_paths = sorted(glob(f"{IMG_DIR}/**/*.jpg", recursive=True))
    
    # Convert to relative paths (relative to IMG_DIR, as used in ground truth keys)
    relative_paths = []
    for p in img_paths:
        rel = os.path.relpath(p, start=IMG_DIR).replace("\\", "/")
        relative_paths.append(rel)
    
    total_count = len(relative_paths)
    print(f"found {total_count} images total")
    
    # Deterministic shuffle with fixed seed
    random.seed(SEED)
    shuffled = relative_paths.copy()
    random.shuffle(shuffled)
    
    # Split
    val_count = int(total_count * VAL_RATIO)
    test_count = total_count - val_count
    
    val_images = shuffled[:val_count]
    test_images = shuffled[val_count:]
    
    # Sort for reproducibility in file output (optional, but cleaner)
    val_images.sort()
    test_images.sort()
    
    # Assert correctness
    assert len(val_images) + len(test_images) == total_count, "Split counts don't add up!"
    
    # Write files
    with open(val_path, "w") as f:
        for img in val_images:
            f.write(img + "\n")
            
    with open(test_path, "w") as f:
        for img in test_images:
            f.write(img + "\n")
    
    print(f"validation split: {len(val_images)} images ({VAL_RATIO*100:.0f}%)")
    print(f"test split: {len(test_images)} images ({TEST_RATIO*100:.0f}%)")
    print(f"total: {len(val_images) + len(test_images)} images")
    assert len(val_images) + len(test_images) == total_count, f"Split counts don't match! {len(val_images)} + {len(test_images)} != {total_count}"
    print(f"saved to {SPLITS_DIR}/")
    print(f"   val.txt")
    print(f"   test.txt")

if __name__ == "__main__":
    main()
