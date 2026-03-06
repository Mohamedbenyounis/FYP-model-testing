#!/usr/bin/env python
"""
PART 0 — Extract ChokePoint archives and discover structure.

Usage:
    python scripts/chokepoint_prepare.py --data_root "C:\\Users\\Mohamed\\zenodo" \
        --out_root data/chokepoint --extract
"""

import os
import sys
import tarfile
import lzma
import io
import argparse
import shutil

EXPECTED_ARCHIVES = [
    "groundtruth.tar.xz",
    "P1E.tar.xz",
    "P1E_S1.tar.xz",
    "P1E_S2.tar.xz",
]


def extract_simple(archive_path, dest_dir, label=""):
    """Extract a .tar.xz archive to dest_dir."""
    print(f"  Extracting {label or os.path.basename(archive_path)} ...")
    with lzma.open(archive_path) as xz:
        with tarfile.open(fileobj=xz) as tar:
            tar.extractall(dest_dir)
    print(f"    -> {dest_dir}")


def extract_nested(archive_path, dest_dir, label=""):
    """Extract a .tar.xz that contains nested .tar.xz files (P1E_S1, P1E_S2)."""
    print(f"  Extracting {label or os.path.basename(archive_path)} (nested) ...")
    with lzma.open(archive_path) as xz:
        with tarfile.open(fileobj=xz) as outer:
            for member in outer.getmembers():
                if member.name.endswith(".tar.xz"):
                    cam_name = member.name.replace(".tar.xz", "")
                    print(f"    -> nested: {member.name}")
                    inner_f = outer.extractfile(member)
                    inner_bytes = inner_f.read()
                    with lzma.open(io.BytesIO(inner_bytes)) as inner_xz:
                        with tarfile.open(fileobj=inner_xz) as inner_tar:
                            inner_tar.extractall(dest_dir)
                    print(f"       extracted to {dest_dir}/{cam_name}/")


def discover_structure(raw_dir):
    """Print the discovered structure after extraction."""
    print("\n=== Discovered Structure ===\n")

    # Groundtruth
    gt_dir = os.path.join(raw_dir, "groundtruth")
    if os.path.isdir(gt_dir):
        xmls = sorted([f for f in os.listdir(gt_dir) if f.endswith(".xml")])
        print(f"Groundtruth XMLs: {len(xmls)}")
        for x in xmls[:6]:
            print(f"  {x}")
        if len(xmls) > 6:
            print(f"  ... ({len(xmls)} total)")
    else:
        print("WARNING: groundtruth/ not found")

    # Full-frame directories (from P1E_S1/P1E_S2)
    print()
    frame_dirs = []
    for entry in sorted(os.listdir(raw_dir)):
        d = os.path.join(raw_dir, entry)
        if os.path.isdir(d) and entry.startswith("P1E_S") and "_C" in entry:
            # Check if it contains frame JPGs directly
            jpgs = [f for f in os.listdir(d) if f.endswith(".jpg")]
            if jpgs:
                frame_dirs.append((entry, len(jpgs)))

    if frame_dirs:
        print(f"Full-frame directories: {len(frame_dirs)}")
        for name, count in frame_dirs:
            print(f"  {name}/: {count} JPG frames")
    else:
        print("WARNING: No full-frame JPG directories found")

    # Cropped face directories (from P1E.tar.xz)
    crop_dirs = []
    for entry in sorted(os.listdir(raw_dir)):
        d = os.path.join(raw_dir, entry)
        if os.path.isdir(d) and entry.startswith("P1E_S") and "_C" in entry:
            # Check if it contains person-ID subdirectories with PGMs
            person_subdirs = [
                sd for sd in os.listdir(d) if os.path.isdir(os.path.join(d, sd))
                and sd.isdigit()
            ]
            if person_subdirs:
                total_pgm = sum(
                    len([f for f in os.listdir(os.path.join(d, sd))
                         if f.endswith(".pgm")])
                    for sd in person_subdirs
                )
                crop_dirs.append((entry, len(person_subdirs), total_pgm))

    if crop_dirs:
        print(f"\nCropped-face directories: {len(crop_dirs)}")
        for name, n_ids, n_pgm in crop_dirs[:6]:
            print(f"  {name}/: {n_ids} identities, {n_pgm} PGM crops")
        if len(crop_dirs) > 6:
            print(f"  ... ({len(crop_dirs)} total)")

    return frame_dirs, crop_dirs


def main():
    ap = argparse.ArgumentParser(description="Extract ChokePoint archives.")
    ap.add_argument("--data_root", required=True,
                    help="Directory containing downloaded .tar.xz files")
    ap.add_argument("--out_root", default="data/chokepoint",
                    help="Output directory (default: data/chokepoint)")
    ap.add_argument("--extract", action="store_true",
                    help="Actually extract (otherwise just discover)")
    args = ap.parse_args()

    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    out_root = (args.out_root if os.path.isabs(args.out_root)
                else os.path.join(project_dir, args.out_root))
    raw_dir = os.path.join(out_root, "raw")

    # 1. Check archives exist
    print("=== Checking archives ===\n")
    for name in EXPECTED_ARCHIVES:
        path = os.path.join(args.data_root, name)
        if os.path.exists(path):
            sz = os.path.getsize(path) / 1e6
            print(f"  [OK] {name}  ({sz:.1f} MB)")
        else:
            print(f"  [MISSING] {name}")

    # 2. Extract
    if args.extract:
        print("\n=== Extracting ===\n")
        os.makedirs(raw_dir, exist_ok=True)

        # groundtruth
        gt_arc = os.path.join(args.data_root, "groundtruth.tar.xz")
        if os.path.exists(gt_arc):
            extract_simple(gt_arc, raw_dir, "groundtruth.tar.xz")

        # P1E (cropped faces)
        p1e_arc = os.path.join(args.data_root, "P1E.tar.xz")
        if os.path.exists(p1e_arc):
            extract_simple(p1e_arc, raw_dir, "P1E.tar.xz (cropped faces)")

        # P1E_S1, P1E_S2 (full frames, nested)
        for sn in ["P1E_S1", "P1E_S2"]:
            arc = os.path.join(args.data_root, f"{sn}.tar.xz")
            if os.path.exists(arc):
                extract_nested(arc, raw_dir, f"{sn}.tar.xz (full frames)")

    # 3. Discover
    if os.path.isdir(raw_dir):
        discover_structure(raw_dir)
    else:
        print(f"\nraw_dir not found: {raw_dir}")
        print("Run with --extract to extract archives first.")


if __name__ == "__main__":
    main()
