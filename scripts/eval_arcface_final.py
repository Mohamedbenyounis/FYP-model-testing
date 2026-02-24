#!/usr/bin/env python
"""
Stage 2 — Final ArcFace evaluation on TEST using frozen best variant.

Loads:   results[/<exp>]/arcface_best_variant.json   (selected on VAL)
Outputs: results[/<exp>]/arcface_final_test.json
         results[/<exp>]/arcface_final_test.csv      (single-row for reporting)
"""

import os
import sys
import csv
import json
import argparse
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

import sweep_arcface_refinements                # noqa: E402
from sweep_arcface_refinements import (         # noqa: E402
    VariantArcFaceExtractor,
    get_or_extract_embeddings,
    build_centroids_with_strategy,
    eval_identification,
    build_pairs,
    eval_verification_at_threshold,
    embedding_tag,
    set_exp_dirs,
    FAR_TARGETS,
)


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate best ArcFace variant on TEST (frozen from VAL).")
    ap.add_argument("--split", default="test", choices=["test"],
                    help="Split to evaluate (default: test)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--force", action="store_true",
                    help="Force re-extraction of embeddings")
    ap.add_argument("--exp", type=str, default=None,
                    help="Experiment folder name (e.g. exp_150ids)")
    args = ap.parse_args()

    set_exp_dirs(args.exp)
    EMBED_DIR   = sweep_arcface_refinements.EMBED_DIR
    RESULTS_DIR = sweep_arcface_refinements.RESULTS_DIR

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # ── load best variant selected on VAL ────────────────────────────────────
    best_path = os.path.join(RESULTS_DIR, "arcface_best_variant.json")
    if not os.path.exists(best_path):
        print(f"error: {best_path} not found.")
        print("Run first: python scripts/sweep_arcface_refinements.py --split val")
        sys.exit(1)

    with open(best_path) as f:
        best = json.load(f)

    vid       = best["variant_id"]
    agg       = best["aggregation"]
    use_align = bool(best["use_alignment"])
    clahe     = bool(best["clahe"])
    gamma     = best["gamma"] if best["gamma"] != "none" else None
    topk_k    = best.get("topk_k", 2)
    frozen_thresholds = best["thresholds"]       # {"0.001": t, "0.01": t, …}

    print(f"Best variant (from VAL): {vid}")
    print(f"  aggregation  : {agg}")
    print(f"  alignment    : {int(use_align)}")
    print(f"  clahe        : {int(clahe)}")
    print(f"  gamma        : {gamma or 'none'}")
    print(f"  frozen thresholds: {frozen_thresholds}")

    # ── load / extract TEST embeddings ───────────────────────────────────────
    tag    = embedding_tag(use_align, clahe, gamma)
    g_path = os.path.join(EMBED_DIR, f"{tag}_test_gallery.npz")
    p_path = os.path.join(EMBED_DIR, f"{tag}_test_probe.npz")

    extractor = None
    if args.force or not (os.path.exists(g_path) and os.path.exists(p_path)):
        print("\nTest embeddings not cached — extracting ...")
        extractor = VariantArcFaceExtractor(device=args.device)

    g_embs, g_ids, p_embs, p_ids, det_fail = get_or_extract_embeddings(
        extractor, "test", use_align, clahe, gamma, args.force)

    # ── 1:N identification ───────────────────────────────────────────────────
    gid_list, centroids = build_centroids_with_strategy(
        g_embs, g_ids, agg, topk_k)
    rank1, rank5 = eval_identification(p_embs, p_ids, gid_list, centroids)

    # ── 1:1 verification with frozen thresholds ─────────────────────────────
    genuine, impostor = build_pairs(p_embs, p_ids, gid_list, centroids)

    verif = {}
    for ft in FAR_TARGETS:
        key   = str(ft)
        thresh = frozen_thresholds[key]
        tar, far = eval_verification_at_threshold(genuine, impostor, thresh)
        verif[key] = {
            "threshold": thresh,
            "TAR": round(tar, 4),
            "FAR": round(far, 4),
        }

    # ── assemble result ──────────────────────────────────────────────────────
    result = {
        "variant_id":    vid,
        "split":         "test",
        "aggregation":   agg,
        "use_alignment": int(use_align),
        "clahe":         int(clahe),
        "gamma":         str(gamma) if gamma else "none",
        "topk_k":        topk_k,
        "rank1":         round(rank1, 4),
        "rank5":         round(rank5, 4),
        "verification":  verif,
        "det_failures":  det_fail,
    }

    # ── save JSON ────────────────────────────────────────────────────────────
    json_path = os.path.join(RESULTS_DIR, "arcface_final_test.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=4)
    print(f"\nsaved: {json_path}")

    # ── save single-row CSV ──────────────────────────────────────────────────
    csv_row = {
        "variant_id":      vid,
        "aggregation":     agg,
        "use_alignment":   int(use_align),
        "clahe":           int(clahe),
        "gamma":           str(gamma) if gamma else "none",
        "rank1":           round(rank1, 4),
        "rank5":           round(rank5, 4),
        "TAR_at_FAR_0.1%": verif["0.001"]["TAR"],
        "TAR_at_FAR_1%":   verif["0.01"]["TAR"],
        "TAR_at_FAR_5%":   verif["0.05"]["TAR"],
        "det_failures":    det_fail,
    }
    csv_path = os.path.join(RESULTS_DIR, "arcface_final_test.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_row.keys()))
        writer.writeheader()
        writer.writerow(csv_row)
    print(f"saved: {csv_path}")

    # ── summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print(f"FINAL TEST RESULT  —  variant: {vid}")
    print("=" * 60)
    print(f"  Rank-1       : {rank1:.4f}")
    print(f"  Rank-5       : {rank5:.4f}")
    for ft in FAR_TARGETS:
        k   = str(ft)
        pct = f"{ft * 100:.1f}%"
        print(f"  TAR@FAR={pct:<5}: {verif[k]['TAR']:.4f}  "
              f"(thresh={verif[k]['threshold']:.4f}, "
              f"FAR={verif[k]['FAR']:.4f})")
    print(f"  Det failures : {det_fail}")
    print("=" * 60)


if __name__ == "__main__":
    main()
