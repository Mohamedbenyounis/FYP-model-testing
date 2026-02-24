#!/usr/bin/env python
"""
Stage 2 — ArcFace refinement sweep on VAL split.

Experiments
-----------
A) Gallery aggregation: mean, median, topk_mean
B) Alignment toggle: aligned (1) vs unaligned (0) — if InsightFace supports
C) Verification at FAR targets: 0.1 %, 1 %, 5 %
D) Optional preprocessing: CLAHE, gamma  (default OFF)

Outputs
-------
results/arcface_refinements_val.csv
results/arcface_best_variant.json
"""

import os
import sys
import csv
import json
import argparse
import numpy as np
import cv2

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

SPLITS_DIR  = os.path.join(parent_dir, "splits")
EMBED_DIR   = os.path.join(parent_dir, "embeddings")
RESULTS_DIR = os.path.join(parent_dir, "results")

FAR_TARGETS = [0.001, 0.01, 0.05]          # 0.1 %, 1 %, 5 %


def set_exp_dirs(exp):
    """Override module-level dirs when --exp is given."""
    global SPLITS_DIR, EMBED_DIR, RESULTS_DIR
    if exp:
        SPLITS_DIR  = os.path.join(parent_dir, "splits", exp)
        EMBED_DIR   = os.path.join(parent_dir, "embeddings", exp)
        RESULTS_DIR = os.path.join(parent_dir, "results", exp)


# ── I/O helpers ──────────────────────────────────────────────────────────────

def load_csv(csv_path):
    """Return list of (identity, image_path)."""
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["identity"], row["image_path"]))
    return rows


def embedding_tag(use_alignment, clahe, gamma):
    """Unique cache tag for an embedding-variant configuration."""
    parts = ["arcface"]
    if not use_alignment:
        parts.append("noalign")
    if clahe:
        parts.append("clahe")
    if gamma is not None and str(gamma).lower() != "none":
        parts.append(f"gamma{gamma}")
    return "_".join(parts)


# ── ArcFace variant extractor ───────────────────────────────────────────────

class VariantArcFaceExtractor:
    """InsightFace buffalo_s with alignment toggle and face-crop preprocessing."""

    def __init__(self, device="cpu"):
        from insightface.app import FaceAnalysis

        providers = (
            ["CUDAExecutionProvider"] if device == "cuda"
            else ["CPUExecutionProvider"]
        )
        self.app = FaceAnalysis(name="buffalo_s", providers=providers)
        self.app.prepare(ctx_id=0, det_size=(640, 640))

        # ── access recognition model for manual embedding ──
        self.rec_model = None
        try:
            if isinstance(self.app.models, dict):
                self.rec_model = self.app.models.get("recognition", None)
            else:                                          # older insightface
                for m in self.app.models:
                    if getattr(m, "taskname", "") == "recognition":
                        self.rec_model = m
                        break
        except Exception:
            pass

        # ── norm_crop for controlled alignment ──
        self.norm_crop = None
        try:
            from insightface.utils.face_align import norm_crop
            self.norm_crop = norm_crop
        except ImportError:
            pass

        self.alignment_toggleable = (
            self.rec_model is not None
            and hasattr(self.rec_model, "get_feat")
            and self.norm_crop is not None
        )

    # ── detection ────────────────────────────────────────────────────────────

    def _detect_largest_face(self, img):
        """Return (Face, detect_img) with canvas-padding fallback."""
        detect_img = img
        faces = self.app.get(detect_img)
        if not faces:
            h, w = img.shape[:2]
            canvas = np.zeros((h * 3, w * 3, 3), dtype=np.uint8)
            canvas[h : h * 2, w : w * 2, :] = img
            detect_img = canvas
            faces = self.app.get(detect_img)
        if not faces:
            return None, detect_img
        face = max(
            faces,
            key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
        )
        return face, detect_img

    # ── face-crop preprocessing ──────────────────────────────────────────────

    @staticmethod
    def _preprocess_crop(crop, clahe=False, gamma=None):
        """Apply CLAHE and/or gamma correction to a BGR face crop."""
        if clahe:
            lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
            cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            lab[:, :, 0] = cl.apply(lab[:, :, 0])
            crop = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if gamma is not None and str(gamma).lower() != "none":
            g = float(gamma)
            table = np.array(
                [((i / 255.0) ** (1.0 / g)) * 255 for i in range(256)]
            ).astype("uint8")
            crop = cv2.LUT(crop, table)
        return crop

    # ── embedding extraction ─────────────────────────────────────────────────

    def extract(self, image_path, use_alignment=True, clahe=False, gamma=None):
        """Return 512-d embedding or *None*."""
        img = cv2.imread(image_path)
        if img is None:
            return None

        face, detect_img = self._detect_largest_face(img)
        if face is None:
            return None

        needs_manual = (
            (not use_alignment)
            or clahe
            or (gamma is not None and str(gamma).lower() != "none")
        )

        # Fast path: aligned + no preprocessing → pre-computed embedding
        if not needs_manual:
            return face.embedding.astype(np.float32)

        # Manual path requires recognition model access
        if self.rec_model is None:
            return face.embedding.astype(np.float32)

        # Build 112×112 face crop
        if use_alignment and face.kps is not None:
            crop = self.norm_crop(detect_img, face.kps, image_size=112)
        else:
            bbox = face.bbox.astype(int)
            x1, y1 = max(0, bbox[0]), max(0, bbox[1])
            x2 = min(detect_img.shape[1], bbox[2])
            y2 = min(detect_img.shape[0], bbox[3])
            if x2 <= x1 or y2 <= y1:
                return face.embedding.astype(np.float32)
            crop = cv2.resize(detect_img[y1:y2, x1:x2], (112, 112))

        crop = self._preprocess_crop(crop, clahe, gamma)
        emb = self.rec_model.get_feat(crop).flatten()
        return emb.astype(np.float32)


# ── Embedding caching ───────────────────────────────────────────────────────

def _batch_extract(extractor, csv_path, out_path, label,
                   use_alignment=True, clahe=False, gamma=None):
    """Extract and save .npz; return failure count."""
    rows = load_csv(csv_path)
    embeddings, identities, paths = [], [], []
    failed = 0
    total = len(rows)

    for i, (ident, img_path) in enumerate(rows):
        if (i + 1) % 25 == 0 or (i + 1) == total:
            print(f"     {label}: {i + 1}/{total}", end="\r")
        emb = extractor.extract(img_path, use_alignment=use_alignment,
                                clahe=clahe, gamma=gamma)
        if emb is None:
            failed += 1
            continue
        embeddings.append(emb)
        identities.append(ident)
        paths.append(img_path)

    print(f"     {label}: {total} images, {failed} failed, "
          f"{len(embeddings)} embeddings")

    emb_np = (np.array(embeddings, dtype=np.float32)
              if embeddings else np.zeros((0, 512), dtype=np.float32))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path, embeddings=emb_np,
             identities=np.array(identities), paths=np.array(paths))
    return failed


def get_or_extract_embeddings(extractor, split, use_alignment, clahe, gamma,
                              force=False):
    """Load cached embeddings or extract new ones.

    Returns (gallery_embs, gallery_ids, probe_embs, probe_ids, total_failures).
    """
    tag = embedding_tag(use_alignment, clahe, gamma)
    g_path = os.path.join(EMBED_DIR, f"{tag}_{split}_gallery.npz")
    p_path = os.path.join(EMBED_DIR, f"{tag}_{split}_probe.npz")

    if not force and os.path.exists(g_path) and os.path.exists(p_path):
        print(f"  loading cached: {tag}_{split}")
        gd = np.load(g_path, allow_pickle=True)
        pd = np.load(p_path, allow_pickle=True)
        g_csv = os.path.join(SPLITS_DIR, f"vgg_{split}_gallery.csv")
        p_csv = os.path.join(SPLITS_DIR, f"vgg_{split}_probe.csv")
        g_fail = len(load_csv(g_csv)) - len(gd["embeddings"])
        p_fail = len(load_csv(p_csv)) - len(pd["embeddings"])
        return (gd["embeddings"], gd["identities"],
                pd["embeddings"], pd["identities"], g_fail + p_fail)

    if extractor is None:
        raise RuntimeError(
            f"Embeddings not cached for {tag}_{split} and no extractor provided."
        )

    print(f"  extracting: {tag}_{split}")
    g_csv = os.path.join(SPLITS_DIR, f"vgg_{split}_gallery.csv")
    p_csv = os.path.join(SPLITS_DIR, f"vgg_{split}_probe.csv")
    g_fail = _batch_extract(extractor, g_csv, g_path, "gallery",
                            use_alignment, clahe, gamma)
    p_fail = _batch_extract(extractor, p_csv, p_path, "probe",
                            use_alignment, clahe, gamma)

    gd = np.load(g_path, allow_pickle=True)
    pd = np.load(p_path, allow_pickle=True)
    return (gd["embeddings"], gd["identities"],
            pd["embeddings"], pd["identities"], g_fail + p_fail)


# ── Aggregation strategies ──────────────────────────────────────────────────

def l2_norm(x):
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-10)


def aggregate_mean(embs):
    """Mean-pool (baseline)."""
    return embs.mean(axis=0)


def aggregate_median(embs):
    """Element-wise median."""
    return np.median(embs, axis=0)


def aggregate_topk_mean(embs, k=2):
    """Mean of the *k* gallery embeddings most similar to each other."""
    if len(embs) <= k:
        return embs.mean(axis=0)
    normed = l2_norm(embs)
    sim = normed @ normed.T
    np.fill_diagonal(sim, 0.0)
    quality = sim.sum(axis=1) / max(len(embs) - 1, 1)
    topk_idx = np.argsort(-quality)[:k]
    return embs[topk_idx].mean(axis=0)


def build_centroids_with_strategy(embs, ids, strategy, topk_k=2):
    """Gallery centroids using *strategy*; returns (id_list, centroids)."""
    unique = sorted(set(ids))
    centroids = []
    for uid in unique:
        mask = ids == uid
        id_embs = embs[mask]
        if strategy == "topk_mean":
            c = aggregate_topk_mean(id_embs, k=topk_k)
        elif strategy == "median":
            c = aggregate_median(id_embs)
        else:
            c = aggregate_mean(id_embs)
        centroids.append(c)
    return unique, l2_norm(np.array(centroids, dtype=np.float32))


# ── Evaluation ──────────────────────────────────────────────────────────────

def eval_identification(probe_embs, probe_ids, gallery_ids, centroids):
    probe_normed = l2_norm(probe_embs)
    sim = probe_normed @ centroids.T
    r1 = r5 = 0
    total = len(probe_embs)
    for i in range(total):
        ranked = [gallery_ids[j] for j in np.argsort(-sim[i])]
        if ranked[0] == probe_ids[i]:
            r1 += 1
        if probe_ids[i] in ranked[:5]:
            r5 += 1
    return (r1 / total if total else 0.0,
            r5 / total if total else 0.0)


def build_pairs(probe_embs, probe_ids, gallery_ids, centroids, seed=42):
    """Genuine + impostor cosine-similarity scores."""
    rng = np.random.RandomState(seed)
    id_to_idx = {gid: i for i, gid in enumerate(gallery_ids)}
    genuine, impostor = [], []
    probe_normed = l2_norm(probe_embs)
    for i in range(len(probe_normed)):
        true_id = probe_ids[i]
        if true_id not in id_to_idx:
            continue
        genuine.append(float(probe_normed[i] @ centroids[id_to_idx[true_id]]))
        wrong = [gid for gid in gallery_ids if gid != true_id]
        if not wrong:
            continue
        wid = wrong[rng.randint(len(wrong))]
        impostor.append(float(probe_normed[i] @ centroids[id_to_idx[wid]]))
    return np.array(genuine), np.array(impostor)


def find_threshold_at_far(genuine, impostor, target_far=0.01):
    thresholds = np.linspace(-1.0, 1.0, 10001)
    best_thresh, best_tar = 1.0, 0.0
    for t in thresholds:
        far = np.mean(impostor >= t)
        tar = np.mean(genuine >= t)
        if far <= target_far and tar >= best_tar:
            best_tar = tar
            best_thresh = t
    return best_thresh, best_tar


def eval_verification_at_threshold(genuine, impostor, threshold):
    return float(np.mean(genuine >= threshold)), float(np.mean(impostor >= threshold))


# ── Full variant evaluation ─────────────────────────────────────────────────

def evaluate_variant(gallery_embs, gallery_ids, probe_embs, probe_ids,
                     aggregation, topk_k=2):
    """Run identification + multi-FAR verification for one variant.

    Returns dict with rank1, rank5, tar_at_far, thresholds.
    """
    gid_list, centroids = build_centroids_with_strategy(
        gallery_embs, gallery_ids, aggregation, topk_k)

    rank1, rank5 = eval_identification(
        probe_embs, probe_ids, gid_list, centroids)

    genuine, impostor = build_pairs(
        probe_embs, probe_ids, gid_list, centroids)

    thresholds = {}
    tar_results = {}
    for ft in FAR_TARGETS:
        thresh, tar = find_threshold_at_far(genuine, impostor, ft)
        thresholds[str(ft)] = round(thresh, 4)
        tar_results[ft] = round(tar, 4)

    return {
        "rank1": round(rank1, 4),
        "rank5": round(rank5, 4),
        "tar_at_far": tar_results,
        "thresholds": thresholds,
    }


# ── Main sweep ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Stage 2 — ArcFace refinement sweep (VAL only).")
    ap.add_argument("--split", default="val", choices=["val"],
                    help="Split to evaluate (default: val)")
    ap.add_argument("--topk_k", type=int, default=2,
                    help="k for topk_mean aggregation (default: 2)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--run_preprocessing", action="store_true",
                    help="Also sweep CLAHE / gamma preprocessing variants")
    ap.add_argument("--force", action="store_true",
                    help="Force re-extraction of embeddings")
    ap.add_argument("--exp", type=str, default=None,
                    help="Experiment folder name (e.g. exp_150ids)")
    args = ap.parse_args()

    set_exp_dirs(args.exp)
    split = args.split
    os.makedirs(RESULTS_DIR, exist_ok=True)

    aggregations = ["mean", "median", "topk_mean"]

    # ── initialise extractor ─────────────────────────────────────────────────
    print("Initialising ArcFace extractor ...")
    extractor = VariantArcFaceExtractor(device=args.device)

    # ── build embedding-config grid ──────────────────────────────────────────
    # Each entry: (use_alignment, clahe, gamma)
    emb_configs = [(True, False, None)]              # aligned, no preproc

    if extractor.alignment_toggleable:
        emb_configs.append((False, False, None))     # unaligned
        print("  alignment toggle : SUPPORTED")
    else:
        print("  alignment toggle : NOT SUPPORTED "
              "(InsightFace alignment is integral)")

    if args.run_preprocessing:
        emb_configs.append((True, True,  None))      # CLAHE
        emb_configs.append((True, False, "0.7"))     # gamma 0.7
        emb_configs.append((True, False, "1.3"))     # gamma 1.3

    # ── sweep ────────────────────────────────────────────────────────────────
    results_rows = []
    all_variants = {}

    for use_align, clahe, gamma in emb_configs:
        g_embs, g_ids, p_embs, p_ids, det_fail = get_or_extract_embeddings(
            extractor, split, use_align, clahe, gamma, args.force)

        for agg in aggregations:
            vid = f"{agg}_align{int(use_align)}"
            if clahe:
                vid += "_clahe"
            if gamma and str(gamma).lower() != "none":
                vid += f"_gamma{gamma}"

            print(f"\n  evaluating variant: {vid}")
            res = evaluate_variant(g_embs, g_ids, p_embs, p_ids,
                                   agg, args.topk_k)

            row = {
                "variant_id":       vid,
                "aggregation":      agg,
                "use_alignment":    int(use_align),
                "clahe":            int(clahe),
                "gamma":            str(gamma) if gamma else "none",
                "rank1":            res["rank1"],
                "rank5":            res["rank5"],
                "TAR_at_FAR_0.1%":  res["tar_at_far"][0.001],
                "TAR_at_FAR_1%":    res["tar_at_far"][0.01],
                "TAR_at_FAR_5%":    res["tar_at_far"][0.05],
                "det_failures":     det_fail,
            }
            results_rows.append(row)
            all_variants[vid] = {
                **row,
                "thresholds": res["thresholds"],
                "topk_k": args.topk_k,
            }

    # ── save CSV ─────────────────────────────────────────────────────────────
    csv_path = os.path.join(RESULTS_DIR, "arcface_refinements_val.csv")
    fieldnames = list(results_rows[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results_rows)
    print(f"\nsaved: {csv_path}")

    # ── select best variant ──────────────────────────────────────────────────
    # Highest Rank-1 → tie-break by TAR@FAR1 % → simplicity (fewer steps)
    simplicity_agg = {"mean": 0, "median": 1, "topk_mean": 2}

    def sort_key(r):
        sc = (simplicity_agg.get(r["aggregation"], 99)
              + (0 if r["use_alignment"] else 1)
              + r["clahe"]
              + (0 if r["gamma"] == "none" else 1))
        return (-r["rank1"], -r["TAR_at_FAR_1%"], sc)

    sorted_rows = sorted(results_rows, key=sort_key)
    best_id = sorted_rows[0]["variant_id"]
    best_data = all_variants[best_id]

    best_path = os.path.join(RESULTS_DIR, "arcface_best_variant.json")
    with open(best_path, "w") as f:
        json.dump(best_data, f, indent=4)
    print(f"saved: {best_path}")

    # ── summary table ────────────────────────────────────────────────────────
    print("\n" + "=" * 95)
    print("REFINEMENT SWEEP RESULTS (VAL)")
    print("=" * 95)
    hdr = (f"{'Variant':<30} {'R-1':>6} {'R-5':>6} "
           f"{'TAR@0.1%':>9} {'TAR@1%':>8} {'TAR@5%':>8} {'Fail':>5}")
    print(hdr)
    print("-" * 95)
    for r in sorted_rows:
        mark = " <-- BEST" if r["variant_id"] == best_id else ""
        print(f"{r['variant_id']:<30} "
              f"{r['rank1']:>6.4f} {r['rank5']:>6.4f} "
              f"{r['TAR_at_FAR_0.1%']:>9.4f} {r['TAR_at_FAR_1%']:>8.4f} "
              f"{r['TAR_at_FAR_5%']:>8.4f} {r['det_failures']:>5}{mark}")
    print("=" * 95)
    print(f"\nBest variant: {best_id}")


if __name__ == "__main__":
    main()
