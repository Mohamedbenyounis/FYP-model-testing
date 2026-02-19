import os
from glob import glob


def load_split_images(split_name, img_dir, splits_dir):
    """
    Load image paths based on split selection.

    Args:
        split_name: "val", "test", or "all"
        img_dir: Base directory for images
        splits_dir: Directory containing split files

    Returns:
        List of absolute image paths
    """
    if split_name == "all":
        return sorted(glob(f"{img_dir}/**/*.jpg", recursive=True))

    split_file = os.path.join(splits_dir, f"{split_name}.txt")
    if not os.path.exists(split_file):
        raise FileNotFoundError(
            f"Split file not found: {split_file}\n"
            f"Run: python scripts/make_splits.py"
        )

    with open(split_file, "r") as f:
        rel_paths = [line.strip() for line in f if line.strip()]

    # Convert to absolute paths
    abs_paths = [os.path.join(img_dir, p) for p in rel_paths]
    return abs_paths
