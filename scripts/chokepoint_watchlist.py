#!/usr/bin/env python
"""
PART 3 — Build val and test watchlists for ChokePoint (open-set CCTV).

MODE A (identity-level split, leakage-free):
  - VAL watchlist: subset of val identities (rest are "unknown" for threshold tuning)
  - TEST watchlist: separate subset of test identities (built from test only)

For each watchlist identity, picks gallery_frames_per_id frames for enrollment.

Usage:
    python scripts/chokepoint_watchlist.py \
        --split_dir data/chokepoint/splits \
        --seed 42 --watchlist_ids 10 --gallery_frames_per_id 5
"""

import os
import sys
import csv
import json
import random
import argparse
from collections import defaultdict

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)


def build_watchlist(ids, id_frames, n_watchlist, gallery_per_id, rng):
    """
    Select watchlist identities and gallery frames.

    Returns:
        watchlist: dict { subject_id: [gallery_frame_paths] }
        watchlist_ids: list of selected IDs
        unknown_ids: list of remaining IDs
    """
    available_ids = sorted(ids)
    n_watchlist = min(n_watchlist, len(available_ids))

    # Select watchlist identities
    rng_copy = random.Random(rng.random())
    watchlist_ids = sorted(rng_copy.sample(available_ids, n_watchlist))
    unknown_ids = sorted(set(available_ids) - set(watchlist_ids))

    watchlist = {}
    for sid in watchlist_ids:
        frames = id_frames[sid]
        # Pick gallery frames (from earliest frames for consistency)
        sorted_frames = sorted(frames, key=lambda r: r["frame_number"])
        n_pick = min(gallery_per_id, len(sorted_frames))
        gallery = sorted_frames[:n_pick]
        watchlist[sid] = [r["frame_path"] for r in gallery]

    return watchlist, watchlist_ids, unknown_ids


def main():
    ap = argparse.ArgumentParser(description="Build ChokePoint watchlists.")
    ap.add_argument("--split_dir", default="data/chokepoint/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--watchlist_ids", type=int, default=10,
                    help="Number of identities on each watchlist")
    ap.add_argument("--gallery_frames_per_id", type=int, default=5,
                    help="Gallery frames per watchlist identity")
    ap.add_argument("--out_dir", default="results/chokepoint")
    args = ap.parse_args()

    split_dir = (args.split_dir if os.path.isabs(args.split_dir)
                 else os.path.join(project_dir, args.split_dir))
    out_dir = (args.out_dir if os.path.isabs(args.out_dir)
               else os.path.join(project_dir, args.out_dir))

    rng = random.Random(args.seed)

    total_gallery_removed = 0

    # Read val and test frames
    for mode in ["val", "test"]:
        frames_path = os.path.join(split_dir, f"{mode}_frames.csv")
        ids_path = os.path.join(split_dir, f"{mode}_ids.txt")

        with open(ids_path) as f:
            ids = [line.strip() for line in f if line.strip()]

        with open(frames_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

        id_frames = defaultdict(list)
        for r in rows:
            if r["frame_path"]:
                id_frames[r["subject_id"]].append(r)

        # --- FIX #1: For TEST, cap watchlist_ids to guarantee >=2 unknowns ---
        n_wl = args.watchlist_ids
        if mode == "test":
            max_wl = max(len(ids) - 2, 1)  # leave at least 2 unknowns
            if n_wl > max_wl:
                print(f"  [FIX #1] Capping TEST watchlist from {n_wl} "
                      f"to {max_wl} (guarantees {len(ids)-max_wl} unknowns)")
                n_wl = max_wl
        n_wl = min(n_wl, len(ids))

        watchlist, wl_ids, unk_ids = build_watchlist(
            ids, id_frames, n_wl, args.gallery_frames_per_id, rng)

        result = {
            "mode": mode,
            "seed": args.seed,
            "watchlist_ids": wl_ids,
            "unknown_ids": unk_ids,
            "gallery_frames_per_id": args.gallery_frames_per_id,
            "gallery": watchlist,
        }

        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"watchlist_{mode}.json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        # --- FIX #2: Remove gallery frames from probe set ---
        gallery_paths = set()
        for paths in watchlist.values():
            gallery_paths.update(paths)

        probe_rows = [r for r in rows if r["frame_path"] not in gallery_paths]
        n_removed = len(rows) - len(probe_rows)
        total_gallery_removed += n_removed

        # Read fieldnames from the original CSV for consistent output
        with open(frames_path) as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames

        probe_path = os.path.join(split_dir, f"{mode}_probe_frames.csv")
        with open(probe_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(probe_rows)

        print(f"\n=== {mode.upper()} Watchlist ===")
        print(f"Watchlist IDs ({len(wl_ids)}): {wl_ids}")
        print(f"Unknown IDs ({len(unk_ids)}):  {unk_ids}")
        for sid, paths in watchlist.items():
            print(f"  {sid}: {len(paths)} gallery frames")
        print(f"Saved: {out_path}")
        print(f"  Probe frames: {len(probe_rows)} "
              f"({n_removed} gallery frames removed)")
        print(f"  Saved probe: {probe_path}")

    print(f"\n=== Summary ===")
    print(f"Total gallery frames removed from probe sets: "
          f"{total_gallery_removed}")


if __name__ == "__main__":
    main()
