#!/usr/bin/env python
"""
Download & index the aligned verification benchmark pack from Kaggle.

Source:  yakhyokhuja/agedb-30-calfw-cplfw-lfw-aligned-112x112
Images:  112x112 aligned BMP
Pairs:   6 000 per benchmark (3 000 genuine + 3 000 impostor)

Outputs:
    data/benchmarks/<set_name>_index.csv
  with columns: pair_id, img1_path, img2_path, label
"""

import os
import sys
import csv
import argparse

import kagglehub

DATASET_ID = "yakhyokhuja/agedb-30-calfw-cplfw-lfw-aligned-112x112"

BENCHMARKS = {
    "agedb30": {"ann": "agedb_30_ann.txt", "img_dir": "agedb_30_112x112"},
    "calfw":   {"ann": "calfw_ann.txt",    "img_dir": "calfw_112x112"},
    "cplfw":   {"ann": "cplfw_ann.txt",    "img_dir": "cplfw_112x112"},
    "lfw":     {"ann": "lfw_ann.txt",      "img_dir": "lfw_112x112"},
}

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)


def download_dataset():
    """Download dataset via kagglehub and return the local root path."""
    print(f"Downloading {DATASET_ID} via kagglehub ...")
    path = kagglehub.dataset_download(DATASET_ID)
    print(f"Dataset root: {path}")
    return path


def find_val_dir(dataset_root):
    """Locate the 'val' subfolder that contains annotations + image dirs."""
    val_dir = os.path.join(dataset_root, "val")
    if os.path.isdir(val_dir):
        return val_dir
    # Fall-back: root might be the val dir itself
    if os.path.exists(os.path.join(dataset_root, "agedb_30_ann.txt")):
        return dataset_root
    raise FileNotFoundError(
        f"Cannot find annotation files in {dataset_root} or {val_dir}")


def parse_annotation(val_dir, bench_key):
    """Parse an annotation file and return list of (label, img1_abs, img2_abs)."""
    info = BENCHMARKS[bench_key]
    ann_path = os.path.join(val_dir, info["ann"])
    pairs = []
    with open(ann_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 3:
                continue
            label = int(parts[0])
            img1 = os.path.join(val_dir, parts[1])
            img2 = os.path.join(val_dir, parts[2])
            pairs.append((label, img1, img2))
    return pairs


def write_index_csv(pairs, output_path):
    """Write pairs to a CSV with columns: pair_id, img1_path, img2_path, label."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "img1_path", "img2_path", "label"])
        for i, (label, img1, img2) in enumerate(pairs):
            writer.writerow([i, img1, img2, label])
    return len(pairs)


def main():
    ap = argparse.ArgumentParser(
        description="Download benchmark pack and create pair index CSVs.")
    ap.add_argument("--benchmarks", nargs="*", default=None,
                    choices=list(BENCHMARKS.keys()),
                    help="Which benchmarks to index (default: all)")
    args = ap.parse_args()

    benchmarks = args.benchmarks or list(BENCHMARKS.keys())

    # 1. Download
    dataset_root = download_dataset()
    val_dir = find_val_dir(dataset_root)
    print(f"Using val dir: {val_dir}\n")

    # 2. Index each benchmark
    out_dir = os.path.join(parent_dir, "data", "benchmarks")
    os.makedirs(out_dir, exist_ok=True)

    for bench in benchmarks:
        pairs = parse_annotation(val_dir, bench)
        n_gen = sum(1 for l, _, _ in pairs if l == 1)
        n_imp = sum(1 for l, _, _ in pairs if l == 0)

        csv_path = os.path.join(out_dir, f"{bench}_index.csv")
        n = write_index_csv(pairs, csv_path)

        print(f"{bench:>8}: {n:,} pairs  ({n_gen:,} genuine, {n_imp:,} impostor)")
        print(f"          saved: {csv_path}")

    # 3. Verify images exist (spot-check first pair of each)
    print("\nSpot-check: verifying first pair images exist ...")
    ok = True
    for bench in benchmarks:
        pairs = parse_annotation(val_dir, bench)
        if pairs:
            _, img1, img2 = pairs[0]
            for p in (img1, img2):
                if not os.path.exists(p):
                    print(f"  ✗ MISSING: {p}")
                    ok = False
    if ok:
        print("  ✓ all spot-checks passed")

    print("\nDone.")


if __name__ == "__main__":
    main()
