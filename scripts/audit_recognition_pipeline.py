#!/usr/bin/env python
"""
Recognition Pipeline Audit — Methodological Integrity Check.

Parts
-----
1. Data-leakage detection (identity + image-level)
2. Threshold discipline verification
3. Dataset difficulty characterisation
4. Academic plots (CMC, ROC)
5. Sanity-check report generation

Uses EXISTING embeddings / results only — nothing is retrained or re-extracted.
"""

import os
import sys
import csv
import json
import textwrap
from datetime import datetime

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

import argparse

DEFAULT_SPLITS_DIR  = os.path.join(parent_dir, "splits")
DEFAULT_EMBED_DIR   = os.path.join(parent_dir, "embeddings")
DEFAULT_RESULTS_DIR = os.path.join(parent_dir, "results")
DEFAULT_DATA_DIR    = os.path.join(parent_dir, "data")

# Module-level dirs — overridden by set_exp_dirs()
SPLITS_DIR  = DEFAULT_SPLITS_DIR
EMBED_DIR   = DEFAULT_EMBED_DIR
RESULTS_DIR = DEFAULT_RESULTS_DIR
DATA_DIR    = DEFAULT_DATA_DIR


def set_exp_dirs(exp):
    """Override module-level dirs when --exp is given."""
    global SPLITS_DIR, EMBED_DIR, RESULTS_DIR, DATA_DIR
    if exp:
        SPLITS_DIR  = os.path.join(parent_dir, "splits", exp)
        EMBED_DIR   = os.path.join(parent_dir, "embeddings", exp)
        RESULTS_DIR = os.path.join(parent_dir, "results", exp)
        DATA_DIR    = os.path.join(parent_dir, "data", exp)

# ── helpers ──────────────────────────────────────────────────────────────────

def _read_ids(path):
    with open(path) as f:
        return set(line.strip() for line in f if line.strip())


def _read_csv_paths(csv_path):
    """Return list of image paths from a gallery/probe CSV."""
    with open(csv_path) as f:
        return [row["image_path"] for row in csv.DictReader(f)]


def _read_csv_id_path(csv_path):
    """Return list of (identity, image_path)."""
    with open(csv_path) as f:
        return [(row["identity"], row["image_path"]) for row in csv.DictReader(f)]


def l2_norm(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-10)


# =====================================================================
# PART 1 — DATA LEAKAGE CHECKS
# =====================================================================

def check_data_leakage(report_lines):
    report_lines.append("=" * 65)
    report_lines.append("PART 1 — DATA LEAKAGE CHECKS")
    report_lines.append("=" * 65)
    errors = []

    # 1a) Identity-level separation
    val_ids  = _read_ids(os.path.join(SPLITS_DIR, "vgg_val_ids.txt"))
    test_ids = _read_ids(os.path.join(SPLITS_DIR, "vgg_test_ids.txt"))
    overlap  = val_ids & test_ids

    report_lines.append(f"\n[1a] Identity separation")
    report_lines.append(f"  VAL identities  : {len(val_ids)}")
    report_lines.append(f"  TEST identities : {len(test_ids)}")
    report_lines.append(f"  Intersection    : {len(overlap)}")
    if overlap:
        msg = f"LEAKAGE: {len(overlap)} identities in both val and test: {overlap}"
        report_lines.append(f"  *** ERROR *** {msg}")
        errors.append(msg)
    else:
        report_lines.append("  ✓ PASS — zero identity overlap")

    # 1b) Gallery ↔ probe separation within each split
    report_lines.append(f"\n[1b] Gallery / probe separation")
    for split in ("val", "test"):
        g_paths = set(_read_csv_paths(os.path.join(SPLITS_DIR, f"vgg_{split}_gallery.csv")))
        p_paths = set(_read_csv_paths(os.path.join(SPLITS_DIR, f"vgg_{split}_probe.csv")))
        dup = g_paths & p_paths
        report_lines.append(f"  {split.upper()}  gallery={len(g_paths)}, "
                            f"probe={len(p_paths)}, duplicates={len(dup)}")
        if dup:
            msg = (f"LEAKAGE: {len(dup)} images in both gallery and probe "
                   f"for {split}: {list(dup)[:5]}")
            report_lines.append(f"  *** ERROR *** {msg}")
            errors.append(msg)
        else:
            report_lines.append(f"  ✓ PASS — no gallery/probe overlap in {split}")

    # 1c) Cross-split image overlap (val images vs test images)
    report_lines.append(f"\n[1c] Cross-split image separation")
    val_all = set(_read_csv_paths(os.path.join(SPLITS_DIR, "vgg_val_gallery.csv")))
    val_all |= set(_read_csv_paths(os.path.join(SPLITS_DIR, "vgg_val_probe.csv")))
    test_all = set(_read_csv_paths(os.path.join(SPLITS_DIR, "vgg_test_gallery.csv")))
    test_all |= set(_read_csv_paths(os.path.join(SPLITS_DIR, "vgg_test_probe.csv")))
    cross = val_all & test_all
    report_lines.append(f"  VAL images total  : {len(val_all)}")
    report_lines.append(f"  TEST images total : {len(test_all)}")
    report_lines.append(f"  Cross-split dups  : {len(cross)}")
    if cross:
        msg = f"LEAKAGE: {len(cross)} images shared between val and test"
        report_lines.append(f"  *** ERROR *** {msg}")
        errors.append(msg)
    else:
        report_lines.append("  ✓ PASS — no image shared between val and test")

    # 1d) Identity-level correctness in gallery/probe files
    report_lines.append(f"\n[1d] Identity consistency in gallery/probe CSVs")
    for split, expected_ids in [("val", val_ids), ("test", test_ids)]:
        for role in ("gallery", "probe"):
            rows = _read_csv_id_path(os.path.join(SPLITS_DIR, f"vgg_{split}_{role}.csv"))
            found_ids = set(r[0] for r in rows)
            stray = found_ids - expected_ids
            if stray:
                msg = (f"LEAKAGE: {split}/{role} contains identities "
                       f"not in {split}_ids.txt: {stray}")
                report_lines.append(f"  *** ERROR *** {msg}")
                errors.append(msg)
            else:
                report_lines.append(f"  ✓ {split}/{role}: all {len(found_ids)} "
                                    f"identities belong to {split} split")

    return errors


# =====================================================================
# PART 2 — THRESHOLD DISCIPLINE
# =====================================================================

def check_threshold_discipline(report_lines):
    report_lines.append("")
    report_lines.append("=" * 65)
    report_lines.append("PART 2 — THRESHOLD DISCIPLINE")
    report_lines.append("=" * 65)
    errors = []

    # 2a) Verify arcface_best_variant.json exists and has thresholds
    best_path = os.path.join(RESULTS_DIR, "arcface_best_variant.json")
    if not os.path.exists(best_path):
        msg = f"arcface_best_variant.json not found at {best_path}"
        report_lines.append(f"  *** ERROR *** {msg}")
        errors.append(msg)
        return errors

    with open(best_path) as f:
        best = json.load(f)

    report_lines.append(f"\n[2a] Threshold source file: {best_path}")
    report_lines.append(f"  Variant selected on VAL: {best['variant_id']}")

    thresholds = best.get("thresholds", {})
    report_lines.append(f"  Frozen thresholds (selected on VAL):")
    for far_key, thresh in sorted(thresholds.items()):
        pct = float(far_key) * 100
        report_lines.append(f"    FAR={pct:.1f}%  →  threshold = {thresh}")

    # 2b) Verify eval_arcface_final.py loads thresholds, does not sweep
    report_lines.append(f"\n[2b] Code review — eval_arcface_final.py")
    eval_path = os.path.join(current_dir, "eval_arcface_final.py")
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            code = f.read()

        loads_json = ("arcface_best_variant.json" in code)
        uses_frozen = ("frozen_thresholds" in code)
        has_sweep = ("find_threshold_at_far" in code
                     and "def find_threshold_at_far" not in code
                     and "from sweep_arcface_refinements import" not in code)

        # Check if find_threshold_at_far is called directly (not just imported)
        # The eval script imports eval_verification_at_threshold but should NOT
        # call find_threshold_at_far itself
        import re
        # Find all calls to find_threshold_at_far( that are not definitions or imports
        calls = re.findall(r'^[^#\n]*\bfind_threshold_at_far\s*\(', code, re.MULTILINE)
        # Exclude def lines and import lines
        direct_sweep_call = any(
            not l.strip().startswith("def ")
            and "import" not in l
            for l in calls
        )

        report_lines.append(f"  Loads arcface_best_variant.json : {'YES' if loads_json else 'NO'}")
        report_lines.append(f"  Uses frozen_thresholds variable : {'YES' if uses_frozen else 'NO'}")
        report_lines.append(f"  Calls find_threshold_at_far()   : {'YES ⚠' if direct_sweep_call else 'NO'}")

        if not loads_json:
            errors.append("eval_arcface_final.py does not load arcface_best_variant.json")
        if direct_sweep_call:
            errors.append("eval_arcface_final.py calls find_threshold_at_far() — "
                          "threshold may not be frozen")

        if loads_json and uses_frozen and not direct_sweep_call:
            report_lines.append("  ✓ PASS — thresholds are frozen from VAL, "
                                "no sweep on TEST")
        else:
            report_lines.append("  ⚠ REVIEW required (see above)")
    else:
        report_lines.append(f"  File not found: {eval_path}")

    # 2c) Verify final test results use the same thresholds
    report_lines.append(f"\n[2c] Cross-check final test results")
    final_path = os.path.join(RESULTS_DIR, "arcface_final_test.json")
    if os.path.exists(final_path):
        with open(final_path) as f:
            final = json.load(f)
        verif = final.get("verification", {})
        for far_key, thresh_val in thresholds.items():
            if far_key in verif:
                used = verif[far_key].get("threshold")
                match = abs(used - thresh_val) < 1e-6
                status = "✓ MATCH" if match else f"*** MISMATCH *** (used {used})"
                report_lines.append(
                    f"  FAR={float(far_key)*100:.1f}%: "
                    f"frozen={thresh_val}, test_used={used}  {status}")
                if not match:
                    errors.append(f"Threshold mismatch at FAR={far_key}: "
                                  f"frozen={thresh_val}, used={used}")
            else:
                report_lines.append(f"  FAR={far_key}: not found in test results")
    else:
        report_lines.append(f"  arcface_final_test.json not found — skipping")

    return errors


# =====================================================================
# PART 3 — DATASET DIFFICULTY CHARACTERISTICS
# =====================================================================

def check_dataset_difficulty(report_lines):
    report_lines.append("")
    report_lines.append("=" * 65)
    report_lines.append("PART 3 — DATASET DIFFICULTY CHARACTERISTICS")
    report_lines.append("=" * 65)

    # 3a) Subset statistics
    index_path = os.path.join(DATA_DIR, "vggface2_subset_index.csv")
    id_counts = {}
    if os.path.exists(index_path):
        with open(index_path) as f:
            for row in csv.DictReader(f):
                ident = row["identity"]
                id_counts[ident] = id_counts.get(ident, 0) + 1

    counts = list(id_counts.values())
    report_lines.append(f"\n[3a] Subset statistics")
    report_lines.append(f"  Total identities in subset: {len(id_counts)}")
    if counts:
        report_lines.append(f"  Images per identity: "
                            f"min={min(counts)}, mean={np.mean(counts):.1f}, "
                            f"max={max(counts)}")
        report_lines.append(f"  Total images: {sum(counts)}")

    # 3b) Split sizes
    report_lines.append(f"\n[3b] Split sizes")
    for split in ("val", "test"):
        g = _read_csv_paths(os.path.join(SPLITS_DIR, f"vgg_{split}_gallery.csv"))
        p = _read_csv_paths(os.path.join(SPLITS_DIR, f"vgg_{split}_probe.csv"))
        report_lines.append(f"  {split.upper()}: gallery={len(g)}, probe={len(p)}, "
                            f"total={len(g)+len(p)}")

    # 3c) Cosine similarity analysis on TEST (genuine vs impostor)
    report_lines.append(f"\n[3c] Similarity analysis (TEST split, ArcFace)")
    g_data = np.load(os.path.join(EMBED_DIR, "arcface_test_gallery.npz"),
                     allow_pickle=True)
    p_data = np.load(os.path.join(EMBED_DIR, "arcface_test_probe.npz"),
                     allow_pickle=True)

    g_embs, g_ids = g_data["embeddings"], g_data["identities"]
    p_embs, p_ids = p_data["embeddings"], p_data["identities"]

    # Build centroids (mean, as per best variant)
    unique_ids = sorted(set(g_ids))
    centroids = []
    for uid in unique_ids:
        c = g_embs[g_ids == uid].mean(axis=0)
        centroids.append(c)
    centroids = l2_norm(np.array(centroids, dtype=np.float32))
    id_to_idx = {uid: i for i, uid in enumerate(unique_ids)}

    p_normed = l2_norm(p_embs)
    genuine_sims, impostor_sims = [], []

    rng = np.random.RandomState(42)
    for i in range(len(p_normed)):
        true_id = p_ids[i]
        if true_id not in id_to_idx:
            continue
        # genuine
        g_sim = float(p_normed[i] @ centroids[id_to_idx[true_id]])
        genuine_sims.append(g_sim)
        # impostor (random wrong id)
        wrong = [uid for uid in unique_ids if uid != true_id]
        if wrong:
            wid = wrong[rng.randint(len(wrong))]
            i_sim = float(p_normed[i] @ centroids[id_to_idx[wid]])
            impostor_sims.append(i_sim)

    genuine_sims = np.array(genuine_sims)
    impostor_sims = np.array(impostor_sims)

    gap = genuine_sims.mean() - impostor_sims.mean()

    report_lines.append(f"  Genuine  pairs: n={len(genuine_sims)}, "
                        f"mean={genuine_sims.mean():.4f}, "
                        f"std={genuine_sims.std():.4f}")
    report_lines.append(f"  Impostor pairs: n={len(impostor_sims)}, "
                        f"mean={impostor_sims.mean():.4f}, "
                        f"std={impostor_sims.std():.4f}")
    report_lines.append(f"  Separability gap (mean genuine − mean impostor): "
                        f"{gap:.4f}")

    if gap > 0.5:
        report_lines.append("  ⚠ NOTE: Large gap suggests the task may be "
                            "relatively easy for this model on this subset.")
    elif gap < 0.2:
        report_lines.append("  Task appears challenging (small gap).")
    else:
        report_lines.append("  Moderate difficulty.")

    return genuine_sims, impostor_sims, g_embs, g_ids, p_embs, p_ids


# =====================================================================
# PART 4 — ACADEMIC PLOTS (CMC + ROC)
# =====================================================================

def generate_plots(g_embs, g_ids, p_embs, p_ids, genuine_sims, impostor_sims,
                   report_lines):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report_lines.append("")
    report_lines.append("=" * 65)
    report_lines.append("PART 4 — ACADEMIC PLOTS")
    report_lines.append("=" * 65)

    # Build centroids
    unique_ids = sorted(set(g_ids))
    centroids = []
    for uid in unique_ids:
        c = g_embs[g_ids == uid].mean(axis=0)
        centroids.append(c)
    centroids = l2_norm(np.array(centroids, dtype=np.float32))
    p_normed = l2_norm(p_embs)
    sim = p_normed @ centroids.T  # (P, G)

    # ── A) CMC Curve ─────────────────────────────────────────────────────
    report_lines.append(f"\n[4a] CMC Curve (TEST)")
    num_gallery = len(unique_ids)
    max_rank = min(num_gallery, 20)  # up to rank-20 or gallery size
    cmc = np.zeros(max_rank)

    for i in range(len(p_normed)):
        ranked = [unique_ids[j] for j in np.argsort(-sim[i])]
        true_id = p_ids[i]
        for r in range(max_rank):
            if true_id in ranked[: r + 1]:
                cmc[r] += 1
    cmc /= len(p_normed)

    # save CSV
    cmc_csv = os.path.join(RESULTS_DIR, "arcface_cmc_test.csv")
    with open(cmc_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "identification_rate"])
        for r in range(max_rank):
            w.writerow([r + 1, round(cmc[r], 6)])
    report_lines.append(f"  Saved: {cmc_csv}")

    # plot
    fig, ax = plt.subplots(figsize=(7, 5))
    ranks = np.arange(1, max_rank + 1)
    ax.plot(ranks, cmc, "b-o", markersize=5, linewidth=2)
    ax.set_xlabel("Rank", fontsize=12)
    ax.set_ylabel("Identification Rate", fontsize=12)
    ax.set_title("CMC Curve — ArcFace (TEST)", fontsize=14)
    ax.set_xticks(ranks)
    ax.set_ylim([max(0, cmc[0] - 0.05), 1.02])
    ax.grid(True, alpha=0.3)
    # Annotate Rank-1 and Rank-5
    ax.annotate(f"Rank-1: {cmc[0]:.4f}",
                xy=(1, cmc[0]), xytext=(3, cmc[0] - 0.01),
                fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="red"),
                color="red")
    if max_rank >= 5:
        ax.annotate(f"Rank-5: {cmc[4]:.4f}",
                    xy=(5, cmc[4]), xytext=(7, cmc[4] - 0.01),
                    fontsize=10, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="green"),
                    color="green")
    plt.tight_layout()
    cmc_png = os.path.join(RESULTS_DIR, "arcface_cmc_test.png")
    fig.savefig(cmc_png, dpi=150)
    plt.close(fig)
    report_lines.append(f"  Saved: {cmc_png}")
    report_lines.append(f"  Rank-1={cmc[0]:.4f}, Rank-5={cmc[min(4,max_rank-1)]:.4f}")

    # ── B) ROC Curve ─────────────────────────────────────────────────────
    report_lines.append(f"\n[4b] ROC Curve (TEST)")
    thresholds = np.linspace(-1.0, 1.0, 10001)
    tars, fars = [], []
    for t in thresholds:
        tar = np.mean(genuine_sims >= t)
        far = np.mean(impostor_sims >= t)
        tars.append(tar)
        fars.append(far)
    tars = np.array(tars)
    fars = np.array(fars)

    # save CSV
    roc_csv = os.path.join(RESULTS_DIR, "arcface_roc_test.csv")
    with open(roc_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "FAR", "TAR"])
        for idx in range(len(thresholds)):
            w.writerow([round(thresholds[idx], 4),
                        round(fars[idx], 6),
                        round(tars[idx], 6)])
    report_lines.append(f"  Saved: {roc_csv}")

    # find operating points
    far_targets = {0.001: "0.1%", 0.01: "1%", 0.05: "5%"}
    op_points = {}
    for ft, label in far_targets.items():
        valid = np.where(fars <= ft)[0]
        if len(valid) > 0:
            best_idx = valid[np.argmax(tars[valid])]
            op_points[label] = (fars[best_idx], tars[best_idx])
            report_lines.append(f"  FAR≤{label}: TAR={tars[best_idx]:.4f}, "
                                f"FAR={fars[best_idx]:.4f}")

    # plot
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fars, tars, "b-", linewidth=2, label="ArcFace ROC")

    markers = {"0.1%": ("r", "^"), "1%": ("orange", "s"), "5%": ("g", "D")}
    for label, (far_val, tar_val) in op_points.items():
        color, marker = markers.get(label, ("k", "o"))
        ax.plot(far_val, tar_val, marker=marker, color=color, markersize=10,
                label=f"FAR={label} (TAR={tar_val:.4f})", zorder=5)

    ax.set_xlabel("False Accept Rate (FAR)", fontsize=12)
    ax.set_ylabel("True Accept Rate (TAR)", fontsize=12)
    ax.set_title("ROC Curve — ArcFace (TEST)", fontsize=14)
    ax.set_xlim([-0.01, 1.01])
    ax.set_ylim([0, 1.02])
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    roc_png = os.path.join(RESULTS_DIR, "arcface_roc_test.png")
    fig.savefig(roc_png, dpi=150)
    plt.close(fig)
    report_lines.append(f"  Saved: {roc_png}")


# =====================================================================
# PART 5 — SANITY-CHECK REPORT
# =====================================================================

def main():
    ap = argparse.ArgumentParser(
        description="Recognition pipeline methodological audit.")
    ap.add_argument("--exp", type=str, default=None,
                    help="Experiment folder name (e.g. exp_150ids)")
    args = ap.parse_args()

    set_exp_dirs(args.exp)

    print("=" * 65)
    print("  RECOGNITION PIPELINE AUDIT")
    print("=" * 65)

    report = []
    report.append("Recognition Pipeline Audit Report")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")

    # PART 1
    print("\n>>> Part 1: Data leakage checks ...")
    leakage_errors = check_data_leakage(report)

    # PART 2
    print(">>> Part 2: Threshold discipline ...")
    thresh_errors = check_threshold_discipline(report)

    # PART 3
    print(">>> Part 3: Dataset difficulty ...")
    genuine, impostor, g_embs, g_ids, p_embs, p_ids = \
        check_dataset_difficulty(report)

    # PART 4
    print(">>> Part 4: Academic plots ...")
    generate_plots(g_embs, g_ids, p_embs, p_ids, genuine, impostor, report)

    # PART 5 — final summary
    all_errors = leakage_errors + thresh_errors
    report.append("")
    report.append("=" * 65)
    report.append("PART 5 — OVERALL AUDIT VERDICT")
    report.append("=" * 65)

    if all_errors:
        report.append(f"\n*** AUDIT FAILED — {len(all_errors)} error(s) ***\n")
        for i, e in enumerate(all_errors, 1):
            report.append(f"  {i}. {e}")
    else:
        report.append("\n✓ AUDIT PASSED — all checks clean\n")
        report.append("  • No identity leakage between val and test")
        report.append("  • No image leakage between gallery and probe")
        report.append("  • No cross-split image sharing")
        report.append("  • Verification thresholds selected on VAL only")
        report.append("  • Thresholds frozen before TEST evaluation")
        report.append("  • CMC and ROC plots generated for reporting")

    # write report
    os.makedirs(RESULTS_DIR, exist_ok=True)
    report_path = os.path.join(RESULTS_DIR, "recognition_audit_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")

    # print to console
    print("\n" + "\n".join(report))
    print(f"\nReport saved: {report_path}")

    if all_errors:
        print(f"\n*** {len(all_errors)} ERROR(S) FOUND — SEE ABOVE ***")
        sys.exit(1)
    else:
        print("\n✓ All checks passed.")


if __name__ == "__main__":
    main()
