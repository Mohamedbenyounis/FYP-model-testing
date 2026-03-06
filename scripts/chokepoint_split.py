#!/usr/bin/env python
"""
PART 2 — Create identity-level val/test splits for ChokePoint.

Splits by subject_id (identity-level) so no identity leaks between splits.
Optionally samples max_frames_per_id per identity for speed.

Usage:
    python scripts/chokepoint_split.py \
        --index data/chokepoint/index.csv \
        --seed 42 --val_ratio 0.8 --max_ids 30 --max_frames_per_id 100
"""

import os
import sys
import csv
import random
import argparse
from collections import defaultdict

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)


def main():
    ap = argparse.ArgumentParser(description="Split ChokePoint by identity.")
    ap.add_argument("--index", default="data/chokepoint/index.csv")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.8,
                    help="Fraction of identities for VAL (rest = TEST)")
    ap.add_argument("--max_ids", type=int, default=30,
                    help="Max total identities to use (0 = all)")
    ap.add_argument("--max_frames_per_id", type=int, default=100,
                    help="Max frames per identity per split (0 = all)")
    ap.add_argument("--out_dir", default="data/chokepoint/splits")
    args = ap.parse_args()

    index_path = (args.index if os.path.isabs(args.index)
                  else os.path.join(project_dir, args.index))
    out_dir = (args.out_dir if os.path.isabs(args.out_dir)
               else os.path.join(project_dir, args.out_dir))

    # Read index
    with open(index_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Group by subject_id
    id_frames = defaultdict(list)
    for r in rows:
        if r["frame_path"]:  # only frames with full-frame images
            id_frames[r["subject_id"]].append(r)

    all_ids = sorted(id_frames.keys())
    print(f"Total identities with frames: {len(all_ids)}")
    for sid in all_ids:
        print(f"  {sid}: {len(id_frames[sid])} frames")

    # Optionally limit total identities
    rng = random.Random(args.seed)
    if args.max_ids > 0 and len(all_ids) > args.max_ids:
        all_ids = rng.sample(all_ids, args.max_ids)
        all_ids.sort()
        print(f"\nSampled {args.max_ids} identities: {all_ids}")

    # Split identities
    rng.shuffle(all_ids)
    n_val = max(1, int(len(all_ids) * args.val_ratio))
    val_ids = sorted(all_ids[:n_val])
    test_ids = sorted(all_ids[n_val:])

    print(f"\nVAL identities ({len(val_ids)}):  {val_ids}")
    print(f"TEST identities ({len(test_ids)}): {test_ids}")

    # Sample frames per identity
    def sample_frames(ids, max_per_id, seed_offset=0):
        sampled = []
        for sid in ids:
            frames = id_frames[sid]
            r = random.Random(args.seed + seed_offset)
            if max_per_id > 0 and len(frames) > max_per_id:
                frames = r.sample(frames, max_per_id)
            sampled.extend(frames)
        return sampled

    val_frames = sample_frames(val_ids, args.max_frames_per_id, seed_offset=1)
    test_frames = sample_frames(test_ids, args.max_frames_per_id, seed_offset=2)

    # Write outputs
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "val_ids.txt"), "w") as f:
        f.write("\n".join(val_ids) + "\n")
    with open(os.path.join(out_dir, "test_ids.txt"), "w") as f:
        f.write("\n".join(test_ids) + "\n")

    fieldnames = list(rows[0].keys())
    for tag, frames, fname in [
        ("val", val_frames, "val_frames.csv"),
        ("test", test_frames, "test_frames.csv"),
    ]:
        for r in frames:
            r["split_tag"] = tag
        path = os.path.join(out_dir, fname)
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(frames)
        print(f"  {fname}: {len(frames)} rows")

    print(f"\nSaved to {out_dir}/")


if __name__ == "__main__":
    main()
