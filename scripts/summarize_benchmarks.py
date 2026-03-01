#!/usr/bin/env python
"""
Summarize all external benchmark results into one CSV + Markdown table.

Usage:
    python scripts/summarize_benchmarks.py

Reads:   results/benchmarks/<benchmark>/<model>_metrics.json
Saves:   results/benchmarks/summary.csv
         results/benchmarks/summary.md
"""

import os
import sys
import csv
import json
import glob

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)

BENCHMARKS = ["agedb30", "calfw", "cplfw", "lfw"]
MODELS = ["arcface", "facenet"]

COLUMNS = [
    "benchmark", "model", "num_pairs",
    "TAR@FAR=0.1%", "TAR@FAR=1.0%", "TAR@FAR=5.0%",
    "EER", "AUC",
]


def main():
    results_dir = os.path.join(parent_dir, "results", "benchmarks")
    rows = []

    for bench in BENCHMARKS:
        for model in MODELS:
            json_path = os.path.join(results_dir, bench,
                                     f"{model}_metrics.json")
            if not os.path.exists(json_path):
                continue
            with open(json_path) as f:
                m = json.load(f)
            rows.append({
                "benchmark":      bench,
                "model":          model,
                "num_pairs":      m.get("num_pairs", ""),
                "TAR@FAR=0.1%":   m.get("TAR@FAR=0.1%", ""),
                "TAR@FAR=1.0%":   m.get("TAR@FAR=1.0%", ""),
                "TAR@FAR=5.0%":   m.get("TAR@FAR=5.0%", ""),
                "EER":            m.get("EER", ""),
                "AUC":            m.get("AUC", ""),
            })

    if not rows:
        print("No metrics files found. Run eval_benchmark_verification.py first.")
        sys.exit(1)

    # ── CSV ──────────────────────────────────────────────────────────────────
    csv_path = os.path.join(results_dir, "summary.csv")
    os.makedirs(results_dir, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"Saved: {csv_path}")

    # ── Markdown ─────────────────────────────────────────────────────────────
    md_lines = []
    md_lines.append("# External Verification Benchmark Results\n")
    md_lines.append("| Benchmark | Model | Pairs | TAR@FAR=0.1% | "
                    "TAR@FAR=1% | TAR@FAR=5% | EER | AUC |")
    md_lines.append("|---|---|---:|---:|---:|---:|---:|---:|")

    for r in rows:
        def fmt(v):
            if isinstance(v, (int, str)) and not isinstance(v, float):
                return str(v)
            try:
                return f"{float(v):.4f}"
            except (ValueError, TypeError):
                return str(v)

        md_lines.append(
            f"| {r['benchmark']} | {r['model']} | "
            f"{r['num_pairs']} | "
            f"{fmt(r['TAR@FAR=0.1%'])} | "
            f"{fmt(r['TAR@FAR=1.0%'])} | "
            f"{fmt(r['TAR@FAR=5.0%'])} | "
            f"{fmt(r['EER'])} | "
            f"{fmt(r['AUC'])} |")

    md_lines.append("")

    md_path = os.path.join(results_dir, "summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved: {md_path}")

    # ── Console ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 90)
    print("  EXTERNAL VERIFICATION BENCHMARK SUMMARY")
    print("=" * 90)
    header = (f"  {'Benchmark':<10} {'Model':<10} {'Pairs':>6}  "
              f"{'TAR@0.1%':>9} {'TAR@1%':>8} {'TAR@5%':>8}  "
              f"{'EER':>7} {'AUC':>7}")
    print(header)
    print("  " + "-" * 84)
    for r in rows:
        def fv(v):
            try:
                return f"{float(v):.4f}"
            except (ValueError, TypeError):
                return "  —"
        print(f"  {r['benchmark']:<10} {r['model']:<10} {r['num_pairs']:>6}  "
              f"{fv(r['TAR@FAR=0.1%']):>9} {fv(r['TAR@FAR=1.0%']):>8} "
              f"{fv(r['TAR@FAR=5.0%']):>8}  "
              f"{fv(r['EER']):>7} {fv(r['AUC']):>7}")
    print("=" * 90)


if __name__ == "__main__":
    main()
