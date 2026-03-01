#!/usr/bin/env python
"""
Extract pair embeddings for a verification benchmark.

Usage:
    python scripts/extract_pair_embeddings.py --model arcface --benchmark cplfw
    python scripts/extract_pair_embeddings.py --model facenet --benchmark agedb30

Reads:   data/benchmarks/<benchmark>_index.csv
Saves:   embeddings/benchmarks/<benchmark>/<model>_pairs.npz
           arrays: emb1, emb2, labels, img1_paths, img2_paths
"""

import os
import sys
import csv
import argparse
import time

import cv2
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, current_dir)
sys.path.insert(0, parent_dir)

BENCHMARKS = ["agedb30", "calfw", "cplfw", "lfw"]

# ── model loaders ────────────────────────────────────────────────────────────

def load_arcface(device="cpu"):
    """Return (model, extract_fn).  extract_fn(img_bgr_112) → 512-d vector."""
    from insightface.app import FaceAnalysis
    providers = (["CUDAExecutionProvider"] if device == "cuda"
                 else ["CPUExecutionProvider"])
    app = FaceAnalysis(name="buffalo_s", providers=providers)
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
    rec_model = app.models["recognition"]

    def _extract(img_bgr_112):
        """
        Images are pre-aligned 112x112; feed directly to recognition model.
        InsightFace rec model expects (112, 112, 3) BGR uint8.
        """
        # The recognition model's .get() expects an image and a face object
        # with kps for alignment.  Since images are already aligned, we
        # bypass detection and call the model's forward directly.
        blob = cv2.dnn.blobFromImage(
            img_bgr_112, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5),
            swapRB=False)
        emb = rec_model.session.run(
            [rec_model.session.get_outputs()[0].name],
            {rec_model.session.get_inputs()[0].name: blob})[0][0]
        # L2-normalise
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        return emb.astype(np.float32)

    return app, _extract


def load_facenet():
    """Return (model, extract_fn).  extract_fn(img_bgr_112) → 512-d vector."""
    from keras_facenet import FaceNet
    fn = FaceNet()

    def _extract(img_bgr_112):
        # FaceNet expects 160x160 RGB
        img_rgb = cv2.cvtColor(img_bgr_112, cv2.COLOR_BGR2RGB)
        img_160 = cv2.resize(img_rgb, (160, 160), interpolation=cv2.INTER_LINEAR)
        img_160 = np.expand_dims(img_160, axis=0)
        emb = fn.embeddings(img_160)[0]
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        return emb.astype(np.float32)

    return fn, _extract


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Extract pair embeddings for verification benchmark.")
    ap.add_argument("--model", required=True, choices=["arcface", "facenet"])
    ap.add_argument("--benchmark", required=True, choices=BENCHMARKS)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--force", action="store_true",
                    help="Re-extract even if NPZ already exists")
    args = ap.parse_args()

    out_dir = os.path.join(parent_dir, "embeddings", "benchmarks", args.benchmark)
    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f"{args.model}_pairs.npz")

    if os.path.exists(npz_path) and not args.force:
        print(f"Already cached: {npz_path}")
        print("Use --force to re-extract.")
        return

    # 1. Load index
    index_path = os.path.join(parent_dir, "data", "benchmarks",
                              f"{args.benchmark}_index.csv")
    if not os.path.exists(index_path):
        print(f"Index not found: {index_path}")
        print("Run: python scripts/download_benchmark_pack.py")
        sys.exit(1)

    with open(index_path) as f:
        rows = list(csv.DictReader(f))
    print(f"Loaded {len(rows)} pairs from {args.benchmark}")

    # 2. Collect unique images
    img_set = set()
    for r in rows:
        img_set.add(r["img1_path"])
        img_set.add(r["img2_path"])
    print(f"Unique images to embed: {len(img_set)}")

    # 3. Load model
    print(f"\nInitialising {args.model} ...")
    if args.model == "arcface":
        _, extract_fn = load_arcface(device=args.device)
    else:
        _, extract_fn = load_facenet()

    # 4. Extract per-image embeddings (cached in dict)
    print(f"Extracting embeddings for {len(img_set)} unique images ...")
    cache = {}
    t0 = time.time()
    failed = []
    for i, img_path in enumerate(sorted(img_set)):
        if (i + 1) % 500 == 0 or i == 0:
            print(f"  {i+1}/{len(img_set)} ...")
        img = cv2.imread(img_path)
        if img is None:
            failed.append(img_path)
            cache[img_path] = np.zeros(512, dtype=np.float32)
            continue
        cache[img_path] = extract_fn(img)

    elapsed = time.time() - t0
    print(f"Extracted {len(cache)} embeddings in {elapsed:.1f}s "
          f"({len(cache)/elapsed:.0f} img/s)")
    if failed:
        print(f"  ⚠ {len(failed)} images failed to load")

    # 5. Assemble pair arrays
    emb1_list, emb2_list, labels = [], [], []
    img1_paths, img2_paths = [], []
    for r in rows:
        emb1_list.append(cache[r["img1_path"]])
        emb2_list.append(cache[r["img2_path"]])
        labels.append(int(r["label"]))
        img1_paths.append(r["img1_path"])
        img2_paths.append(r["img2_path"])

    np.savez(npz_path,
             emb1=np.array(emb1_list, dtype=np.float32),
             emb2=np.array(emb2_list, dtype=np.float32),
             labels=np.array(labels, dtype=np.int32),
             img1_paths=np.array(img1_paths),
             img2_paths=np.array(img2_paths))
    print(f"\nSaved: {npz_path}")
    print(f"  pairs: {len(labels)}, "
          f"genuine: {sum(labels)}, impostor: {len(labels)-sum(labels)}")


if __name__ == "__main__":
    main()
