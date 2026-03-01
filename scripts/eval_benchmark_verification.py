#!/usr/bin/env python
"""
Verification evaluation on an external benchmark.

Usage:
    python scripts/eval_benchmark_verification.py --model arcface --benchmark cplfw

Reads:   embeddings/benchmarks/<benchmark>/<model>_pairs.npz
Saves:   results/benchmarks/<benchmark>/<model>_metrics.json
         results/benchmarks/<benchmark>/<model>_roc.csv
         results/benchmarks/<benchmark>/<model>_roc.png
"""

import os
import sys
import csv
import json
import argparse

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

BENCHMARKS = ["agedb30", "calfw", "cplfw", "lfw"]
FAR_TARGETS = [0.001, 0.01, 0.05]


def cosine_similarity(emb1, emb2):
    """Row-wise cosine similarity (both assumed L2-normalised)."""
    return np.sum(emb1 * emb2, axis=1)


def compute_roc(sims, labels, n_thresholds=10001):
    """Return (thresholds, TARs, FARs) arrays."""
    thresholds = np.linspace(-1.0, 1.0, n_thresholds)
    genuine = sims[labels == 1]
    impostor = sims[labels == 0]

    tars = np.array([np.mean(genuine >= t) for t in thresholds])
    fars = np.array([np.mean(impostor >= t) for t in thresholds])
    return thresholds, tars, fars


def tar_at_far(tars, fars, target_far):
    """Best TAR where FAR <= target_far."""
    valid = np.where(fars <= target_far)[0]
    if len(valid) == 0:
        return 0.0, 0.0
    best = valid[np.argmax(tars[valid])]
    return float(tars[best]), float(fars[best])


def compute_auc(fars, tars):
    """Trapezoidal AUC under ROC (FAR ascending)."""
    # sort by FAR ascending
    order = np.argsort(fars)
    return float(np.trapz(tars[order], fars[order]))


def compute_eer(fars, tars):
    """Find EER: the point where FAR ≈ FRR (= 1 − TAR)."""
    frrs = 1.0 - tars
    # Find crossing point FAR == FRR
    diffs = fars - frrs
    # Find sign change
    idx = np.where(np.diff(np.sign(diffs)))[0]
    if len(idx) == 0:
        return float(np.min(np.maximum(fars, frrs)))
    i = idx[0]
    # Linear interpolation
    d0, d1 = diffs[i], diffs[i + 1]
    alpha = d0 / (d0 - d1) if d0 != d1 else 0.5
    eer = float(fars[i] + alpha * (fars[i + 1] - fars[i]))
    return eer


def main():
    ap = argparse.ArgumentParser(
        description="Evaluate verification on an external benchmark.")
    ap.add_argument("--model", required=True, choices=["arcface", "facenet"])
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    args = ap.parse_args()

    # 1. Load embeddings
    npz_path = os.path.join(parent_dir, "embeddings", "benchmarks",
                            args.benchmark, f"{args.model}_pairs.npz")
    if not os.path.exists(npz_path):
        print(f"Embeddings not found: {npz_path}")
        print(f"Run: python scripts/extract_pair_embeddings.py "
              f"--model {args.model} --benchmark {args.benchmark}")
        sys.exit(1)

    data = np.load(npz_path, allow_pickle=True)
    emb1 = data["emb1"]
    emb2 = data["emb2"]
    labels = data["labels"]

    n_genuine = int(np.sum(labels == 1))
    n_impostor = int(np.sum(labels == 0))
    print(f"Benchmark : {args.benchmark}")
    print(f"Model     : {args.model}")
    print(f"Pairs     : {len(labels)} ({n_genuine} genuine, {n_impostor} impostor)")

    # 2. Cosine similarity
    sims = cosine_similarity(emb1, emb2)

    # 3. ROC
    thresholds, tars, fars = compute_roc(sims, labels)

    # 4. Metrics
    metrics = {
        "benchmark": args.benchmark,
        "model": args.model,
        "num_pairs": int(len(labels)),
        "num_genuine": n_genuine,
        "num_impostor": n_impostor,
    }

    print(f"\n{'Metric':<25} {'Value':>10}")
    print("-" * 40)

    for ft in FAR_TARGETS:
        t, actual_far = tar_at_far(tars, fars, ft)
        pct = f"{ft*100:.1f}%"
        key = f"TAR@FAR={pct}"
        metrics[key] = round(t, 6)
        metrics[f"actual_FAR_at_{pct}"] = round(actual_far, 6)
        print(f"  TAR@FAR={pct:<6}       {t:>10.4f}  (FAR={actual_far:.4f})")

    auc = compute_auc(fars, tars)
    eer = compute_eer(fars, tars)
    metrics["AUC"] = round(auc, 6)
    metrics["EER"] = round(eer, 6)
    print(f"  {'AUC':<22}  {auc:>10.4f}")
    print(f"  {'EER':<22}  {eer:>10.4f}")

    # 5. Save metrics JSON
    out_dir = os.path.join(parent_dir, "results", "benchmarks", args.benchmark)
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, f"{args.model}_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=4)
    print(f"\nSaved: {json_path}")

    # 6. Save ROC CSV
    roc_csv = os.path.join(out_dir, f"{args.model}_roc.csv")
    with open(roc_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "FAR", "TAR"])
        for i in range(len(thresholds)):
            w.writerow([round(thresholds[i], 4),
                        round(fars[i], 6),
                        round(tars[i], 6)])
    print(f"Saved: {roc_csv}")

    # 7. Plot ROC
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fars, tars, "b-", linewidth=2,
            label=f"{args.model} (AUC={auc:.4f})")

    markers_cfg = {"0.1%": ("r", "^"), "1.0%": ("orange", "s"),
                   "5.0%": ("g", "D")}
    for ft in FAR_TARGETS:
        pct = f"{ft*100:.1f}%"
        t, af = tar_at_far(tars, fars, ft)
        c, m = markers_cfg.get(pct, ("k", "o"))
        ax.plot(af, t, marker=m, color=c, markersize=10,
                label=f"FAR={pct} (TAR={t:.4f})", zorder=5)

    ax.set_xlabel("False Accept Rate (FAR)", fontsize=12)
    ax.set_ylabel("True Accept Rate (TAR)", fontsize=12)
    ax.set_title(f"ROC — {args.model} on {args.benchmark.upper()}", fontsize=14)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0, 1.02])
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)

    # Add EER line
    ax.plot([0, 1], [1, 0], "k--", alpha=0.3, linewidth=1, label="EER line")

    plt.tight_layout()
    roc_png = os.path.join(out_dir, f"{args.model}_roc.png")
    fig.savefig(roc_png, dpi=150)
    plt.close(fig)
    print(f"Saved: {roc_png}")

    print(f"\n{'='*40}")
    print(f"  {args.model} on {args.benchmark}: "
          f"TAR@1%={metrics['TAR@FAR=1.0%']:.4f}, "
          f"EER={eer:.4f}, AUC={auc:.4f}")
    print(f"{'='*40}")


if __name__ == "__main__":
    main()
