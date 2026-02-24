"""
Extract face embeddings for recognition benchmark.

Supports two models:
  arcface  - InsightFace buffalo_s (detect + align + 512-d embedding)
  facenet  - keras_facenet FaceNet (resize 160x160 + 512-d embedding)

Outputs:
    embeddings/<model>_<split>_gallery.npz
    embeddings/<model>_<split>_probe.npz
Each .npz stores: embeddings (float32), identities, paths
"""

import os
import sys
import csv
import argparse
import numpy as np
import cv2

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# paths resolved at runtime based on --exp
DEFAULT_SPLITS_DIR = os.path.join(parent_dir, "splits")
DEFAULT_EMBED_DIR  = os.path.join(parent_dir, "embeddings")


def load_csv(csv_path):
    """Return list of (identity, image_path)."""
    rows = []
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((row["identity"], row["image_path"]))
    return rows


# ── ArcFace (InsightFace buffalo_s) ──────────────────────────────────────────

class ArcFaceExtractor:
    """Wraps InsightFace buffalo_s for detection + aligned embedding."""

    def __init__(self, device="cpu"):
        from insightface.app import FaceAnalysis
        providers = (["CUDAExecutionProvider"] if device == "cuda"
                     else ["CPUExecutionProvider"])
        self.app = FaceAnalysis(name="buffalo_s", providers=providers)
        self.app.prepare(ctx_id=0, det_size=(640, 640))

    def extract(self, image_path):
        """Return 512-d embedding or None."""
        img = cv2.imread(image_path)
        if img is None:
            return None
        faces = self.app.get(img)
        if not faces:
            # try padding for small / tightly-cropped images
            h, w = img.shape[:2]
            canvas = np.zeros((h * 3, w * 3, 3), dtype=np.uint8)
            canvas[h:h * 2, w:w * 2, :] = img
            faces = self.app.get(canvas)
        if not faces:
            return None
        # pick largest face by bbox area
        largest = max(faces,
                      key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding.astype(np.float32)


# ── FaceNet (keras_facenet) ──────────────────────────────────────────────────

class FaceNetExtractor:
    """Wraps keras_facenet for 160x160 embedding extraction."""

    def __init__(self):
        from keras_facenet import FaceNet
        self.embedder = FaceNet()

    def extract(self, image_path):
        """Return 512-d embedding or None."""
        img = cv2.imread(image_path)
        if img is None:
            return None
        # resize to 160x160 as expected by FaceNet
        face = cv2.resize(img, (160, 160))
        emb = self.embedder.embeddings([face])[0]
        return emb.astype(np.float32)


# ── shared processing logic ─────────────────────────────────────────────────

def process_set(extractor, rows, out_path, label):
    """Extract embeddings and save .npz.  Returns failures count."""
    embeddings = []
    identities = []
    paths = []
    failed = 0

    total = len(rows)
    for i, (ident, img_path) in enumerate(rows):
        if (i + 1) % 25 == 0 or (i + 1) == total:
            print(f"   {label}: {i + 1}/{total}", end="\r")
        emb = extractor.extract(img_path)
        if emb is None:
            failed += 1
            continue
        embeddings.append(emb)
        identities.append(ident)
        paths.append(img_path)

    print(f"   {label}: {total} images, {failed} failed, {len(embeddings)} embeddings")

    emb_np = (np.array(embeddings, dtype=np.float32)
              if embeddings else np.zeros((0, 512), dtype=np.float32))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez(out_path,
             embeddings=emb_np,
             identities=np.array(identities),
             paths=np.array(paths))
    print(f"   saved: {out_path}")
    return failed


def main():
    parser = argparse.ArgumentParser(
        description="Extract face embeddings for recognition benchmark."
    )
    parser.add_argument("--model", type=str, required=True,
                        choices=["arcface", "facenet"],
                        help="Which recognition model to use")
    parser.add_argument("--split", type=str, required=True,
                        choices=["val", "test"],
                        help="Which identity split to process")
    parser.add_argument("--device", type=str, default="cpu",
                        choices=["cpu", "cuda"],
                        help="Inference device (default: cpu)")
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if cache exists")
    parser.add_argument("--exp", type=str, default=None,
                        help="Experiment folder name (e.g. exp_150ids)")
    args = parser.parse_args()

    # resolve paths
    if args.exp:
        splits_dir = os.path.join(parent_dir, "splits", args.exp)
        embed_dir  = os.path.join(parent_dir, "embeddings", args.exp)
    else:
        splits_dir = DEFAULT_SPLITS_DIR
        embed_dir  = DEFAULT_EMBED_DIR

    gallery_csv = os.path.join(splits_dir, f"vgg_{args.split}_gallery.csv")
    probe_csv = os.path.join(splits_dir, f"vgg_{args.split}_probe.csv")

    for path in [gallery_csv, probe_csv]:
        if not os.path.exists(path):
            print(f"error: split file not found: {path}")
            print("run first: python scripts/make_vggface2_subset_splits.py")
            sys.exit(1)

    gallery_out = os.path.join(embed_dir, f"{args.model}_{args.split}_gallery.npz")
    probe_out = os.path.join(embed_dir, f"{args.model}_{args.split}_probe.npz")

    if not args.force and os.path.exists(gallery_out) and os.path.exists(probe_out):
        print(f"embeddings already cached for {args.model}/{args.split} "
              f"(use --force to re-extract)")
        return

    print(f"initialising {args.model}...")
    if args.model == "arcface":
        extractor = ArcFaceExtractor(device=args.device)
    else:
        extractor = FaceNetExtractor()

    gallery_rows = load_csv(gallery_csv)
    probe_rows = load_csv(probe_csv)

    print(f"\nprocessing {args.model} / {args.split}:")
    g_fail = process_set(extractor, gallery_rows, gallery_out, "gallery")
    p_fail = process_set(extractor, probe_rows, probe_out, "probe")

    print(f"\ntotal face detection failures: gallery={g_fail}, probe={p_fail}")
    print("done.")


if __name__ == "__main__":
    main()
