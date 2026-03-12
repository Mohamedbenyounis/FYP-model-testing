#!/usr/bin/env python
"""
PART 6 — Compute system-level metrics and generate threshold trade-off plot.

Usage:
    python scripts/chokepoint_metrics.py \
        --val_decisions results/chokepoint/val_decisions.csv \
        --test_decisions results/chokepoint/test_decisions.csv \
        --thresholds results/chokepoint/thresholds.json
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
    """Load decision CSV."""
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    for r in rows:
        r["is_watchlist"] = int(r["is_watchlist"])
        r["detected"] = int(r["detected"])
        r["top1_score"] = float(r["top1_score"])
        r["alert"] = int(r["alert"])
        r["correct_alert"] = int(r["correct_alert"])
        r["latency_ms"] = float(r["latency_ms"])
    return rows


def compute_metrics(rows, threshold, mode_label):
    """Compute system-level metrics for a set of decisions."""
    total = len(rows)
    wl_rows = [r for r in rows if r["is_watchlist"] == 1]
    unk_rows = [r for r in rows if r["is_watchlist"] == 0]

    is_gt_mode = mode_label.startswith("gt")

    # Detection / crop validity on watchlist frames
    wl_detected = sum(1 for r in wl_rows if r["detected"] == 1)
    det_recall_wl = wl_detected / max(len(wl_rows), 1)

    # Apply threshold to recompute alerts (in case test was run with frozen threshold)
    for r in rows:
        if r["detected"] == 1 and r["top1_score"] >= threshold:
            r["_alert"] = 1
            r["_correct"] = (1 if r["is_watchlist"] == 1
                             and r["top1_id"] == r["subject_id"] else 0)
        else:
            r["_alert"] = 0
            r["_correct"] = 0

    # Alerts
    n_alerts = sum(r["_alert"] for r in rows)
    n_correct_alerts = sum(r["_correct"] for r in rows)

    # Watchlist recall (end-to-end: correct alert on watchlist frames)
    wl_correct = sum(r["_correct"] for r in wl_rows)
    wl_recall = wl_correct / max(len(wl_rows), 1)

    # Miss rate = 1 - watchlist recall
    miss_rate = 1.0 - wl_recall

    # FAR_system: among unknown frames that were detected, fraction that trigger alert
    unk_detected = [r for r in unk_rows if r["detected"] == 1]
    unk_alerts = sum(r["_alert"] for r in unk_detected)
    if len(unk_detected) > 0:
        far_system = unk_alerts / len(unk_detected)
    else:
        far_system = 0.0  # no unknown detected frames

    # Alert precision: of all alerts, fraction that are correct
    alert_precision = n_correct_alerts / max(n_alerts, 1)

    # Alert recall: of all watchlist frames, fraction that produce correct alert
    alert_recall = wl_recall

    # Average latency
    latencies = [r["latency_ms"] for r in rows if r["latency_ms"] > 0]
    avg_latency = np.mean(latencies) if latencies else 0.0

    metrics = {
        "mode": mode_label,
        "threshold": threshold,
        "total_frames": total,
        "watchlist_frames": len(wl_rows),
        "unknown_frames": len(unk_rows),
    }

    if is_gt_mode:
        # GT mode: report crop validity rate instead of detection recall
        all_detected = sum(1 for r in rows if r["detected"] == 1)
        metrics["gt_crop_valid_rate"] = round(all_detected / max(total, 1), 4)
        metrics["gt_crop_valid_watchlist"] = round(det_recall_wl, 4)
    else:
        metrics["detection_recall_watchlist"] = round(det_recall_wl, 4)

    metrics.update({
        "watchlist_recall_e2e": round(wl_recall, 4),
        "alert_recall": round(alert_recall, 4),
        "miss_rate": round(miss_rate, 4),
        "false_alert_rate_system": round(far_system, 4),
        "alert_precision": round(alert_precision, 4),
        "total_alerts": n_alerts,
        "correct_alerts": n_correct_alerts,
        "false_alerts_on_unknown": unk_alerts,
        "avg_latency_ms": round(avg_latency, 1),
    })

    return metrics


def plot_threshold_curve(thresholds_json, out_path):
    """Plot FAR_system and watchlist recall vs threshold."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  matplotlib not available — skipping plot")
        return

    curve = thresholds_json.get("curve", [])
    if not curve:
        print("  No curve data in thresholds.json — skipping plot")
        return

    ths = [c[0] for c in curve]
    fars = [c[1] for c in curve]
    recs = [c[2] for c in curve]

    fig, ax1 = plt.subplots(figsize=(8, 5))

    color_far = "tab:red"
    color_rec = "tab:blue"

    ax1.set_xlabel("Cosine Similarity Threshold")
    ax1.set_ylabel("FAR (system)", color=color_far)
    ax1.plot(ths, fars, color=color_far, linewidth=2, label="FAR_system")
    ax1.tick_params(axis="y", labelcolor=color_far)
    ax1.set_ylim(-0.02, 1.02)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Watchlist Recall", color=color_rec)
    ax2.plot(ths, recs, color=color_rec, linewidth=2, label="WL Recall")
    ax2.tick_params(axis="y", labelcolor=color_rec)
    ax2.set_ylim(-0.02, 1.02)

    # Mark chosen threshold
    chosen = thresholds_json.get("threshold", None)
    if chosen is not None:
        ax1.axvline(x=chosen, color="gray", linestyle="--", alpha=0.7)
        ax1.text(chosen + 0.01, 0.95, f"θ={chosen:.3f}",
                 transform=ax1.get_xaxis_transform(), fontsize=9)

    # Mark FAR target
    far_target = thresholds_json.get("far_target", None)
    if far_target is not None:
        ax1.axhline(y=far_target, color=color_far, linestyle=":",
                     alpha=0.5, label=f"FAR target={far_target}")

    fig.suptitle("ChokePoint: Threshold Trade-off (VAL)", fontsize=13)
    fig.legend(loc="upper center", ncol=3, fontsize=9,
               bbox_to_anchor=(0.5, 0.02), fancybox=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved plot: {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Compute ChokePoint metrics.")
    # Legacy single-mode args
    ap.add_argument("--val_decisions", default=None)
    ap.add_argument("--test_decisions", default=None)
    # Comparison mode args (detector vs GT)
    ap.add_argument("--detector_val", default=None)
    ap.add_argument("--detector_test", default=None)
    ap.add_argument("--gt_val", default=None)
    ap.add_argument("--gt_test", default=None)
    # Common
    ap.add_argument("--thresholds", default="results/chokepoint/thresholds.json")
    ap.add_argument("--out_dir", default="results/chokepoint")
    args = ap.parse_args()

    def resolve(p):
        return p if os.path.isabs(p) else os.path.join(project_dir, p)

    th_path = resolve(args.thresholds)
    out_dir = resolve(args.out_dir)

    with open(th_path) as f:
        th_json = json.load(f)
    threshold = th_json["threshold"]
    print(f"Threshold: {threshold:.4f}")

    comparison_mode = (args.detector_val is not None
                       and args.gt_val is not None)

    if comparison_mode:
        # ── Comparison: detector vs GT ──
        all_metrics = {}
        for label, val_arg, test_arg in [
            ("detector", args.detector_val, args.detector_test),
            ("gt", args.gt_val, args.gt_test),
        ]:
            for split, path_arg in [("val", val_arg), ("test", test_arg)]:
                if path_arg is None:
                    continue
                path = resolve(path_arg)
                if not os.path.exists(path):
                    print(f"  SKIP {label}_{split}: {path} not found")
                    continue
                rows = load_decisions(path)
                m = compute_metrics(rows, threshold, f"{label}_{split}")
                key = f"{label}_{split}"
                all_metrics[key] = m
                out_json = os.path.join(out_dir, f"metrics_{key}.json")
                with open(out_json, "w") as f:
                    json.dump(m, f, indent=2)
                print(f"\n=== {label.upper()} {split.upper()} ===")
                for k, v in m.items():
                    print(f"  {k}: {v}")
                print(f"  Saved: {out_json}")

        # Print comparison table
        print("\n" + "=" * 72)
        print("  DETECTOR vs GT CROP COMPARISON")
        print("=" * 72)
        header = (f"  {'Mode':<25} {'WL Recall':>12} "
                  f"{'FAR_sys':>10} {'Precision':>12}")
        print(header)
        print("-" * 72)
        for label in ["detector", "gt"]:
            for split in ["val", "test"]:
                key = f"{label}_{split}"
                if key in all_metrics:
                    m = all_metrics[key]
                    name = f"{label.capitalize()} {split.upper()}"
                    print(f"  {name:<25} "
                          f"{m['watchlist_recall_e2e']*100:>10.2f}% "
                          f"{m['false_alert_rate_system']*100:>8.2f}% "
                          f"{m['alert_precision']*100:>10.2f}%")
        print("=" * 72)

        # Save comparison JSON
        comp_path = os.path.join(out_dir, "pipeline_vs_gt_comparison.json")
        with open(comp_path, "w") as f:
            json.dump(all_metrics, f, indent=2)
        print(f"\nSaved comparison: {comp_path}")

    else:
        # ── Legacy single-mode ──
        val_path = resolve(args.val_decisions
                           or "results/chokepoint/val_decisions.csv")
        if os.path.exists(val_path):
            val_rows = load_decisions(val_path)
            val_metrics = compute_metrics(val_rows, threshold, "val")
            out_val = os.path.join(out_dir, "metrics_val.json")
            with open(out_val, "w") as f:
                json.dump(val_metrics, f, indent=2)
            print(f"\n=== VAL Metrics ===")
            for k, v in val_metrics.items():
                print(f"  {k}: {v}")
            print(f"  Saved: {out_val}")

        if args.test_decisions:
            test_path = resolve(args.test_decisions)
            if os.path.exists(test_path):
                test_rows = load_decisions(test_path)
                test_metrics = compute_metrics(test_rows, threshold, "test")
                out_test = os.path.join(out_dir, "metrics_test.json")
                with open(out_test, "w") as f:
                    json.dump(test_metrics, f, indent=2)
                print(f"\n=== TEST Metrics ===")
                for k, v in test_metrics.items():
                    print(f"  {k}: {v}")
                print(f"  Saved: {out_test}")

    # Plot threshold curve
    plot_path = os.path.join(out_dir, "threshold_curve.png")
    plot_threshold_curve(th_json, plot_path)


if __name__ == "__main__":
    main()
