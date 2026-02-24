#!/usr/bin/env python
"""
Compare two experiments side-by-side.

Usage:
    python scripts/compare_experiments.py --exp_old exp_50ids --exp_new exp_150ids

Reads recognition_results.csv, arcface_sweep_results.csv, and
arcface_final_test.json from each experiment folder and prints a
formatted comparison table.  Also saves a summary text file into
the --exp_new results folder.
"""

import os
import sys
import csv
import json
import argparse
import textwrap

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)


# ── helpers ──────────────────────────────────────────────────────────────────

def _resolve(exp):
    """Return dict of dirs for an experiment."""
    return {
        "splits":     os.path.join(parent_dir, "splits", exp),
        "embeddings": os.path.join(parent_dir, "embeddings", exp),
        "results":    os.path.join(parent_dir, "results", exp),
        "data":       os.path.join(parent_dir, "data", exp),
    }


def _count_ids(splits_dir):
    """Return (val_ids, test_ids) counts."""
    val = test = 0
    p = os.path.join(splits_dir, "vgg_val_ids.txt")
    if os.path.exists(p):
        with open(p) as f:
            val = sum(1 for l in f if l.strip())
    p = os.path.join(splits_dir, "vgg_test_ids.txt")
    if os.path.exists(p):
        with open(p) as f:
            test = sum(1 for l in f if l.strip())
    return val, test


def _count_probes(splits_dir, split):
    """Return number of probe images for a split."""
    p = os.path.join(splits_dir, f"vgg_{split}_probe.csv")
    if not os.path.exists(p):
        return 0
    with open(p) as f:
        return sum(1 for _ in csv.DictReader(f))


def _load_benchmark(results_dir):
    """Load recog_benchmark_test.json → dict keyed by model name."""
    p = os.path.join(results_dir, "recog_benchmark_test.json")
    if not os.path.exists(p):
        return {}
    with open(p) as f:
        return json.load(f)


def _load_final_test(results_dir):
    """Load arcface_final_test.json (stage-2 frozen eval)."""
    p = os.path.join(results_dir, "arcface_final_test.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _load_sweep_best(results_dir):
    """Load arcface_best_variant.json."""
    p = os.path.join(results_dir, "arcface_best_variant.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


def _similarity_gap(embed_dir):
    """Compute genuine-impostor similarity gap from test embeddings."""
    gp = os.path.join(embed_dir, "arcface_test_gallery.npz")
    pp = os.path.join(embed_dir, "arcface_test_probe.npz")
    if not (os.path.exists(gp) and os.path.exists(pp)):
        return None

    g = np.load(gp, allow_pickle=True)
    p = np.load(pp, allow_pickle=True)
    g_embs, g_ids = g["embeddings"], g["identities"]
    p_embs, p_ids = p["embeddings"], p["identities"]

    # L2-normalise
    def norm(x):
        n = np.linalg.norm(x, axis=1, keepdims=True)
        return x / np.maximum(n, 1e-10)

    unique = sorted(set(g_ids))
    centroids = []
    for uid in unique:
        centroids.append(g_embs[g_ids == uid].mean(axis=0))
    centroids = norm(np.array(centroids, dtype=np.float32))
    id2idx = {u: i for i, u in enumerate(unique)}

    p_n = norm(p_embs)
    gen, imp = [], []
    rng = np.random.RandomState(42)
    for i in range(len(p_n)):
        tid = p_ids[i]
        if tid not in id2idx:
            continue
        gen.append(float(p_n[i] @ centroids[id2idx[tid]]))
        wrong = [u for u in unique if u != tid]
        if wrong:
            w = wrong[rng.randint(len(wrong))]
            imp.append(float(p_n[i] @ centroids[id2idx[w]]))

    return np.mean(gen) - np.mean(imp)


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Compare two experiment folders side-by-side.")
    ap.add_argument("--exp_old", required=True,
                    help="Old experiment folder name (e.g. exp_50ids)")
    ap.add_argument("--exp_new", required=True,
                    help="New experiment folder name (e.g. exp_150ids)")
    args = ap.parse_args()

    old = _resolve(args.exp_old)
    new = _resolve(args.exp_new)

    lines = []
    W = 70

    lines.append("=" * W)
    lines.append("  EXPERIMENT COMPARISON")
    lines.append("=" * W)
    lines.append(f"  Old: {args.exp_old}")
    lines.append(f"  New: {args.exp_new}")
    lines.append("")

    # ── 1. Dataset sizes ─────────────────────────────────────────────────
    lines.append("-" * W)
    lines.append("1. DATASET SIZE")
    lines.append("-" * W)
    header = f"  {'Metric':<30} {'Old':>12} {'New':>12}"
    lines.append(header)
    lines.append("  " + "-" * (W - 4))

    for label, dirs in [("Old", old), ("New", new)]:
        pass  # counts printed below

    o_val, o_test = _count_ids(old["splits"])
    n_val, n_test = _count_ids(new["splits"])
    lines.append(f"  {'VAL identities':<30} {o_val:>12} {n_val:>12}")
    lines.append(f"  {'TEST identities':<30} {o_test:>12} {n_test:>12}")
    lines.append(f"  {'Total identities':<30} {o_val+o_test:>12} {n_val+n_test:>12}")

    for split in ("val", "test"):
        op = _count_probes(old["splits"], split)
        np_ = _count_probes(new["splits"], split)
        lines.append(f"  {f'{split.upper()} probes':<30} {op:>12} {np_:>12}")

    # ── 2. Stage-1 benchmark (ArcFace + FaceNet) ────────────────────────
    lines.append("")
    lines.append("-" * W)
    lines.append("2. STAGE 1 — BASELINE RECOGNITION (TEST)")
    lines.append("-" * W)
    header = f"  {'Model':<15} {'Metric':<15} {'Old':>12} {'New':>12} {'Δ':>10}"
    lines.append(header)
    lines.append("  " + "-" * (W - 4))

    ob = _load_benchmark(old["results"])
    nb = _load_benchmark(new["results"])

    for model in ("arcface", "facenet"):
        orow = ob.get(model, {})
        nrow = nb.get(model, {})
        for metric, key in [("rank1", "rank1"), ("rank5", "rank5"),
                            ("TAR@FAR1%", "TAR_at_FAR_target")]:
            ov = float(orow.get(key, 0)) if orow else 0
            nv = float(nrow.get(key, 0)) if nrow else 0
            delta = nv - ov
            sign = "+" if delta >= 0 else ""
            lines.append(
                f"  {model:<15} {metric:<15} {ov:>12.4f} {nv:>12.4f} "
                f"{sign}{delta:>9.4f}")

    # ── 3. Stage-2 ArcFace sweep best variant ────────────────────────────
    lines.append("")
    lines.append("-" * W)
    lines.append("3. STAGE 2 — ARCFACE BEST VARIANT (FROZEN TEST)")
    lines.append("-" * W)

    o_final = _load_final_test(old["results"])
    n_final = _load_final_test(new["results"])

    if o_final and n_final:
        header = f"  {'Metric':<30} {'Old':>12} {'New':>12} {'Δ':>10}"
        lines.append(header)
        lines.append("  " + "-" * (W - 4))

        for m in ("rank1", "rank5"):
            ov = o_final.get(m, 0)
            nv = n_final.get(m, 0)
            delta = nv - ov
            sign = "+" if delta >= 0 else ""
            lines.append(f"  {m:<30} {ov:>12.4f} {nv:>12.4f} {sign}{delta:>9.4f}")

        for far_key in ("0.001", "0.01", "0.05"):
            pct = f"TAR@FAR={float(far_key)*100:.1f}%"
            ov = o_final["verification"].get(far_key, {}).get("TAR", 0)
            nv = n_final["verification"].get(far_key, {}).get("TAR", 0)
            delta = nv - ov
            sign = "+" if delta >= 0 else ""
            lines.append(f"  {pct:<30} {ov:>12.4f} {nv:>12.4f} {sign}{delta:>9.4f}")

        lines.append(f"\n  Old best variant: {o_final.get('variant_id', '?')}")
        lines.append(f"  New best variant: {n_final.get('variant_id', '?')}")
    else:
        lines.append("  (arcface_final_test.json not available for both experiments)")

    # ── 4. Similarity gap (difficulty proxy) ─────────────────────────────
    lines.append("")
    lines.append("-" * W)
    lines.append("4. DATASET DIFFICULTY (genuine-impostor similarity gap)")
    lines.append("-" * W)

    og = _similarity_gap(old["embeddings"])
    ng = _similarity_gap(new["embeddings"])
    if og is not None and ng is not None:
        delta = ng - og
        sign = "+" if delta >= 0 else ""
        lines.append(f"  Old gap: {og:.4f}")
        lines.append(f"  New gap: {ng:.4f}")
        lines.append(f"  Change : {sign}{delta:.4f}")
        if ng < og:
            lines.append("  → New experiment is HARDER (smaller gap)")
        elif ng > og:
            lines.append("  → New experiment is EASIER (larger gap)")
        else:
            lines.append("  → Same difficulty")
    else:
        lines.append("  (embeddings not available for both experiments)")

    lines.append("")
    lines.append("=" * W)

    # ── print & save ─────────────────────────────────────────────────────
    report_text = "\n".join(lines)
    print(report_text)

    out_dir = new["results"]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "exp_comparison_summary.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
