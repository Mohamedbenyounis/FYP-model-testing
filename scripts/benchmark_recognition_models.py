"""
Baseline recognition model benchmark (Stage 1 -- no tuning).

Compares ArcFace vs FaceNet on:
  1) 1:N closed-set identification (Rank-1, Rank-5)
  2) 1:1 verification (TAR @ FAR=1%  --  threshold chosen on VAL, applied on TEST)

Outputs:
    results/recog_benchmark_val.json
    results/recog_benchmark_test.json
"""

import os
import sys
import json
import argparse
import numpy as np
from collections import defaultdict

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# paths resolved at runtime based on --exp
DEFAULT_EMBED_DIR   = os.path.join(parent_dir, "embeddings")
DEFAULT_RESULTS_DIR = os.path.join(parent_dir, "results")
MODELS = ["arcface", "facenet"]


# ── helpers ──────────────────────────────────────────────────────────────────

def load_npz(model, split, role, embed_dir):
    path = os.path.join(embed_dir, f"{model}_{split}_{role}.npz")
    if not os.path.exists(path):
        print(f"error: not found: {path}")
        print(f"run: python scripts/extract_embeddings_recog.py --model {model} --split {split}")
        sys.exit(1)
    data = np.load(path, allow_pickle=True)
    return data["embeddings"], data["identities"], data["paths"]


def l2_norm(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-10)


def build_centroids(embs, ids):
    """Mean-pool gallery embeddings per identity, then L2-normalise."""
    unique = sorted(set(ids))
    centroids = []
    for uid in unique:
        mask = ids == uid
        c = embs[mask].mean(axis=0)
        centroids.append(c)
    centroids = l2_norm(np.array(centroids, dtype=np.float32))
    return unique, centroids


# ── 1:N identification ───────────────────────────────────────────────────────

def eval_identification(probe_embs, probe_ids, gallery_ids, centroids):
    probe_embs = l2_norm(probe_embs)
    sim = probe_embs @ centroids.T  # (P, G)

    r1 = r5 = 0
    total = len(probe_embs)
    for i in range(total):
        ranked = [gallery_ids[j] for j in np.argsort(-sim[i])]
        if ranked[0] == probe_ids[i]:
            r1 += 1
        if probe_ids[i] in ranked[:5]:
            r5 += 1
    return r1 / total if total else 0.0, r5 / total if total else 0.0


# ── 1:1 verification ─────────────────────────────────────────────────────────

def build_pairs(probe_embs, probe_ids, gallery_ids, centroids, seed=42):
    """Build genuine and impostor pairs (probe vs gallery centroid).

    Genuine:  probe embedding  vs  its own identity centroid
    Impostor: probe embedding  vs  a random different identity centroid
    """
    rng = np.random.RandomState(seed)
    id_to_idx = {gid: i for i, gid in enumerate(gallery_ids)}

    genuine_scores = []
    impostor_scores = []

    probe_normed = l2_norm(probe_embs)

    for i in range(len(probe_normed)):
        true_id = probe_ids[i]
        if true_id not in id_to_idx:
            continue
        # genuine
        gen_sim = float(probe_normed[i] @ centroids[id_to_idx[true_id]])
        genuine_scores.append(gen_sim)

        # impostor: pick one random wrong identity
        wrong_ids = [gid for gid in gallery_ids if gid != true_id]
        if not wrong_ids:
            continue
        wrong_id = wrong_ids[rng.randint(len(wrong_ids))]
        imp_sim = float(probe_normed[i] @ centroids[id_to_idx[wrong_id]])
        impostor_scores.append(imp_sim)

    return np.array(genuine_scores), np.array(impostor_scores)


def find_threshold_at_far(genuine, impostor, target_far=0.01):
    """Sweep thresholds to find one achieving FAR <= target_far."""
    thresholds = np.linspace(-1.0, 1.0, 10001)
    best_thresh = 1.0
    best_tar = 0.0

    for t in thresholds:
        far = np.mean(impostor >= t)
        tar = np.mean(genuine >= t)
        if far <= target_far and tar >= best_tar:
            best_tar = tar
            best_thresh = t

    return best_thresh, best_tar


def eval_verification_at_threshold(genuine, impostor, threshold):
    tar = float(np.mean(genuine >= threshold))
    far = float(np.mean(impostor >= threshold))
    return tar, far


# ── main ─────────────────────────────────────────────────────────────────────

def benchmark_model(model, split, threshold_override=None, far_target=0.01,
                    embed_dir=None, splits_dir=None):
    """Run full benchmark for one model on one split. Returns result dict."""
    g_embs, g_ids, _ = load_npz(model, split, "gallery", embed_dir)
    p_embs, p_ids, p_paths = load_npz(model, split, "probe", embed_dir)

    gallery_id_list, centroids = build_centroids(g_embs, g_ids)

    # 1:N identification
    rank1, rank5 = eval_identification(p_embs, p_ids, gallery_id_list, centroids)

    # 1:1 verification
    genuine, impostor = build_pairs(p_embs, p_ids, gallery_id_list, centroids)

    threshold = None
    tar = far = None
    if threshold_override is not None:
        # test mode: apply frozen threshold from val
        tar, far = eval_verification_at_threshold(genuine, impostor, threshold_override)
        threshold = threshold_override
    else:
        # val mode: find threshold at target FAR
        threshold, tar = find_threshold_at_far(genuine, impostor, far_target)
        _, far = eval_verification_at_threshold(genuine, impostor, threshold)

    # count detection failures from embeddings vs split CSV
    gallery_csv_count = len(load_csv_count(
        os.path.join(splits_dir, f"vgg_{split}_gallery.csv")))
    probe_csv_count = len(load_csv_count(
        os.path.join(splits_dir, f"vgg_{split}_probe.csv")))
    gallery_fails = gallery_csv_count - len(g_embs)
    probe_fails = probe_csv_count - len(p_embs)

    return {
        "model": model,
        "split": split,
        "num_gallery_identities": len(gallery_id_list),
        "num_gallery_images": int(len(g_embs)),
        "num_probe_images": int(len(p_embs)),
        "rank1": round(rank1, 4),
        "rank5": round(rank5, 4),
        "verification_threshold": round(threshold, 4) if threshold is not None else None,
        "TAR_at_FAR_target": round(tar, 4) if tar is not None else None,
        "FAR": round(far, 4) if far is not None else None,
        "face_detection_failures": {
            "gallery": gallery_fails,
            "probe": probe_fails,
        },
    }


def load_csv_count(path):
    """Quick row count from a CSV (header excluded)."""
    import csv
    with open(path, "r") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark recognition models (Stage 1 baseline)."
    )
    parser.add_argument("--far_target", type=float, default=0.01,
                        help="Target FAR for verification threshold (default: 0.01)")
    parser.add_argument("--exp", type=str, default=None,
                        help="Experiment folder name (e.g. exp_150ids)")
    args = parser.parse_args()

    # resolve paths
    if args.exp:
        embed_dir   = os.path.join(parent_dir, "embeddings", args.exp)
        results_dir = os.path.join(parent_dir, "results", args.exp)
        splits_dir  = os.path.join(parent_dir, "splits", args.exp)
    else:
        embed_dir   = DEFAULT_EMBED_DIR
        results_dir = DEFAULT_RESULTS_DIR
        splits_dir  = os.path.join(parent_dir, "splits")

    os.makedirs(results_dir, exist_ok=True)

    # ── VAL: find thresholds ──
    print("=" * 60)
    print("VALIDATION SPLIT")
    print("=" * 60)
    val_results = {}
    val_thresholds = {}

    for model in MODELS:
        print(f"\n--- {model} (val) ---")
        res = benchmark_model(model, "val", far_target=args.far_target,
                              embed_dir=embed_dir, splits_dir=splits_dir)
        val_results[model] = res
        val_thresholds[model] = res["verification_threshold"]
        print_result(res)

    val_path = os.path.join(results_dir, "recog_benchmark_val.json")
    with open(val_path, "w") as f:
        json.dump(val_results, f, indent=4)
    print(f"\nsaved: {val_path}")

    # ── TEST: apply frozen thresholds from val ──
    print("\n" + "=" * 60)
    print("TEST SPLIT (frozen thresholds from val)")
    print("=" * 60)
    test_results = {}

    for model in MODELS:
        print(f"\n--- {model} (test) ---")
        frozen_t = val_thresholds[model]
        res = benchmark_model(model, "test", threshold_override=frozen_t,
                              far_target=args.far_target,
                              embed_dir=embed_dir, splits_dir=splits_dir)
        test_results[model] = res
        print_result(res)

    test_path = os.path.join(results_dir, "recog_benchmark_test.json")
    with open(test_path, "w") as f:
        json.dump(test_results, f, indent=4)
    print(f"\nsaved: {test_path}")

    # ── summary table ──
    print("\n" + "=" * 60)
    print("SUMMARY COMPARISON")
    print("=" * 60)
    print(f"{'Model':<12} {'Split':<6} {'Rank-1':>8} {'Rank-5':>8} "
          f"{'TAR@FAR1%':>10} {'Det Fail':>9}")
    print("-" * 60)
    for split_name, results in [("val", val_results), ("test", test_results)]:
        for model in MODELS:
            r = results[model]
            fails = r["face_detection_failures"]["gallery"] + r["face_detection_failures"]["probe"]
            tar_str = f"{r['TAR_at_FAR_target']:.4f}" if r["TAR_at_FAR_target"] is not None else "N/A"
            print(f"{model:<12} {split_name:<6} {r['rank1']:>8.4f} {r['rank5']:>8.4f} "
                  f"{tar_str:>10} {fails:>9}")
    print("=" * 60)


def print_result(res):
    print(f"  identities : {res['num_gallery_identities']}")
    print(f"  gallery    : {res['num_gallery_images']} images")
    print(f"  probes     : {res['num_probe_images']} images")
    print(f"  rank-1     : {res['rank1']:.4f}")
    print(f"  rank-5     : {res['rank5']:.4f}")
    if res["TAR_at_FAR_target"] is not None:
        print(f"  TAR@FAR1%  : {res['TAR_at_FAR_target']:.4f}  "
              f"(threshold={res['verification_threshold']:.4f}, FAR={res['FAR']:.4f})")
    gf = res["face_detection_failures"]["gallery"]
    pf = res["face_detection_failures"]["probe"]
    if gf or pf:
        print(f"  det fails  : gallery={gf}, probe={pf}")


if __name__ == "__main__":
    main()
