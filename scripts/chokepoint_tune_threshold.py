#!/usr/bin/env python
"""
PART 5 — Tune recognition threshold on VAL decisions.

Sweep thresholds to find the one that satisfies FAR_system <= far_target
while maximising watchlist recall.

Usage:
    python scripts/chokepoint_tune_threshold.py \
        --val_decisions results/chokepoint/val_decisions.csv \
        --far_target 0.01
"""

import os
import sys
import csv
import json
import argparse
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)


def load_decisions(path):
    """Load decision CSV, return list of dicts with numeric fields."""
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for r in rows:
        r["is_watchlist"] = int(r["is_watchlist"])
        r["detected"] = int(r["detected"])
        r["top1_score"] = float(r["top1_score"])
    return rows


def compute_far_and_recall(rows, threshold):
    """
    FAR_system = fraction of unknown frames that trigger an alert.
    Watchlist recall = fraction of watchlist frames with a correct alert.
    """
    # Unknown frames: not on watchlist
    unknown = [r for r in rows if r["is_watchlist"] == 0 and r["detected"] == 1]
    watchlist = [r for r in rows if r["is_watchlist"] == 1 and r["detected"] == 1]

    # FAR: among unknown detected frames, how many have top1_score >= threshold
    n_unknown_alert = sum(1 for r in unknown if r["top1_score"] >= threshold)
    far = n_unknown_alert / max(len(unknown), 1)

    # Recall: among watchlist detected frames, how many have correct match
    n_correct = sum(
        1 for r in watchlist
        if r["top1_score"] >= threshold and r["top1_id"] == r["subject_id"]
    )
    recall = n_correct / max(len(watchlist), 1)

    return far, recall, len(unknown), len(watchlist)


def main():
    ap = argparse.ArgumentParser(description="Tune threshold on VAL.")
    ap.add_argument("--val_decisions", default="results/chokepoint/val_decisions.csv")
    ap.add_argument("--far_target", type=float, default=0.01,
                    help="Maximum acceptable system FAR")
    ap.add_argument("--out", default="results/chokepoint/thresholds.json")
    args = ap.parse_args()

    decisions_path = (args.val_decisions if os.path.isabs(args.val_decisions)
                      else os.path.join(project_dir, args.val_decisions))
    out_path = (args.out if os.path.isabs(args.out)
                else os.path.join(project_dir, args.out))

    rows = load_decisions(decisions_path)
    print(f"Loaded {len(rows)} VAL decisions")

    # Sweep thresholds from 0 to 1
    thresholds = np.arange(0.0, 1.001, 0.005)
    best_threshold = 1.0
    best_recall = 0.0
    best_far = 0.0

    print(f"\nSweeping {len(thresholds)} thresholds (FAR target <= {args.far_target})...\n")
    print(f"{'Threshold':>10} {'FAR':>8} {'Recall':>8} {'Accept':>8}")
    print("-" * 40)

    curve = []
    for th in thresholds:
        far, recall, n_unk, n_wl = compute_far_and_recall(rows, th)
        curve.append((float(th), float(far), float(recall)))

        # Accept if FAR <= target
        accept = far <= args.far_target
        if accept and recall >= best_recall:
            best_recall = recall
            best_threshold = float(th)
            best_far = far

        if int(th * 100) % 10 == 0 and abs(th * 100 - int(th * 100)) < 0.01:
            flag = " <-- best" if (accept and recall == best_recall
                                   and th == best_threshold) else ""
            print(f"  {th:>8.3f} {far:>8.4f} {recall:>8.4f} "
                  f"{'YES' if accept else 'no':>8}{flag}")

    print(f"\n=== Best Threshold ===")
    print(f"Threshold:        {best_threshold:.4f}")
    print(f"VAL FAR_system:   {best_far:.4f}")
    print(f"VAL WL Recall:    {best_recall:.4f}")

    result = {
        "far_target": args.far_target,
        "threshold": best_threshold,
        "val_far_system": best_far,
        "val_watchlist_recall": best_recall,
        "curve": curve,  # for plotting
    }

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
