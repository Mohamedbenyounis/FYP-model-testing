#!/usr/bin/env python
"""
PART 4 — End-to-end CCTV pipeline runner for ChokePoint.

Frame → SCRFD detection → alignment → ArcFace embedding → watchlist match → alert.

Usage:
    # VAL (no threshold file needed — records raw scores for tuning)
    python scripts/eval_chokepoint_pipeline.py --mode val --selection_mode largest

    # TEST (uses frozen threshold)
    python scripts/eval_chokepoint_pipeline.py --mode test \
        --thresholds results/chokepoint/thresholds.json --selection_mode largest
"""

import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import cv2

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
sys.path.insert(0, project_dir)


# ── Globals (lazy-loaded) ───────────────────────────────────────────────────

_app = None           # InsightFace FaceAnalysis
_rec_model = None     # recognition sub-model


def get_app():
    """Lazy-load InsightFace buffalo_s with SCRFD."""
    global _app, _rec_model
    if _app is None:
        from insightface.app import FaceAnalysis
        _app = FaceAnalysis(name="buffalo_s",
                            providers=["CPUExecutionProvider"])
        _app.prepare(ctx_id=-1, det_size=(640, 640))
        # Set SCRFD thresholds
        if hasattr(_app, "det_model") and _app.det_model is not None:
            _app.det_model.det_thresh = 0.45
        _rec_model = _app.models["recognition"]
    return _app, _rec_model


def detect_and_embed(frame_bgr):
    """
    Run SCRFD detection + ArcFace embedding on a full frame.

    Returns list of dicts:
        [{ "bbox": [x1,y1,x2,y2], "score": float, "embedding": np.array(512,) }, ...]
    """
    app, _ = get_app()
    faces = app.get(frame_bgr)
    results = []
    for face in faces:
        bbox = face.bbox.astype(int).tolist()
        score = float(face.det_score)
        emb = face.embedding
        # L2-normalise
        emb = emb / (np.linalg.norm(emb) + 1e-10)
        results.append({
            "bbox": bbox,
            "score": score,
            "embedding": emb.astype(np.float32),
        })
    return results


def gt_align_and_embed(frame_bgr, left_eye, right_eye):
    """
    GT mode: align face using ground-truth eye landmarks via similarity
    transform to ArcFace template, then embed directly with the recognition
    model.  Completely bypasses SCRFD detection.

    Args:
        frame_bgr: full frame (BGR)
        left_eye: (x, y) of left eye
        right_eye: (x, y) of right eye

    Returns:
        (embedding, aligned_crop) or (None, None)
    """
    from skimage import transform as trans

    _, rec_model = get_app()

    # ArcFace 112x112 template eye positions
    dst_eyes = np.array([
        [38.2946, 51.6963],   # left eye
        [73.5318, 51.5014],   # right eye
    ], dtype=np.float32)

    src_eyes = np.array([
        [left_eye[0], left_eye[1]],
        [right_eye[0], right_eye[1]],
    ], dtype=np.float32)

    # Fit similarity transform (rotation + scale + translation)
    tform = trans.SimilarityTransform()
    tform.estimate(src_eyes, dst_eyes)
    M = tform.params[0:2, :]

    # Warp full frame to 112x112 aligned crop
    aligned = cv2.warpAffine(frame_bgr, M, (112, 112), borderValue=0.0)

    if aligned is None or aligned.size == 0:
        return None, None

    # Embed directly with recognition model (no detection needed)
    emb = rec_model.get_feat(aligned)
    emb = emb.flatten()
    emb = emb / (np.linalg.norm(emb) + 1e-10)

    return emb.astype(np.float32), aligned


def compute_iou(box_a, box_b):
    """IoU between two [x1,y1,x2,y2] boxes."""
    xa = max(box_a[0], box_b[0])
    ya = max(box_a[1], box_b[1])
    xb = min(box_a[2], box_b[2])
    yb = min(box_a[3], box_b[3])
    inter = max(0, xb - xa) * max(0, yb - ya)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def eye_coords_to_bbox(lx, ly, rx, ry, expand=2.5):
    """
    Approximate a face bbox from eye coordinates.
    Uses inter-ocular distance to estimate face size.
    """
    cx = (lx + rx) / 2.0
    cy = (ly + ry) / 2.0
    iod = max(abs(rx - lx), 1)  # inter-ocular distance
    half = iod * expand / 2.0
    return [int(cx - half), int(cy - half), int(cx + half), int(cy + half)]


def build_gallery_templates(watchlist_json):
    """
    Build gallery templates: mean embedding per watchlist identity.

    Returns dict { subject_id: np.array(512,) }
    """
    gallery = watchlist_json["gallery"]
    templates = {}

    for sid, frame_paths in gallery.items():
        embeddings = []
        for fp in frame_paths:
            if not os.path.exists(fp):
                print(f"  WARNING: gallery frame missing: {fp}")
                continue
            img = cv2.imread(fp)
            if img is None:
                print(f"  WARNING: cannot read gallery frame: {fp}")
                continue
            dets = detect_and_embed(img)
            if dets:
                # Use the detection with highest score
                best = max(dets, key=lambda d: d["score"])
                embeddings.append(best["embedding"])

        if embeddings:
            mean_emb = np.mean(embeddings, axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-10)
            templates[sid] = mean_emb.astype(np.float32)
            print(f"  Gallery {sid}: {len(embeddings)}/{len(frame_paths)} "
                  f"frames embedded")
        else:
            print(f"  WARNING: no embeddings for gallery ID {sid}")

    return templates


def match_to_watchlist(embedding, templates):
    """
    Compare embedding to all watchlist templates.
    Returns (top1_id, top1_score).
    """
    best_id = ""
    best_score = -1.0
    for sid, templ in templates.items():
        score = float(np.dot(embedding, templ))
        if score > best_score:
            best_score = score
            best_id = sid
    return best_id, best_score


def run_pipeline(mode, threshold, split_dir, out_dir, watchlist_path,
                 selection_mode="largest", input_mode="detector",
                 debug_gt=False):
    """Run the full pipeline on val or test frames."""

    # Load watchlist
    with open(watchlist_path) as f:
        wl_json = json.load(f)

    watchlist_ids = set(wl_json["watchlist_ids"])
    all_mode_ids = set(wl_json["watchlist_ids"] + wl_json["unknown_ids"])

    print(f"\n=== Building gallery templates ({mode}) ===")
    templates = build_gallery_templates(wl_json)
    print(f"Gallery: {len(templates)} identities with templates")
    print(f"Input mode: {input_mode}, Selection mode: {selection_mode}\n")

    if not templates:
        print("ERROR: No gallery templates built. Aborting.")
        return

    # Load probe frames (gallery already excluded by watchlist script)
    probe_path = os.path.join(split_dir, f"{mode}_probe_frames.csv")
    if os.path.exists(probe_path):
        frames_path = probe_path
    else:
        # Fallback: use original frames and exclude gallery manually
        frames_path = os.path.join(split_dir, f"{mode}_frames.csv")

    with open(frames_path) as f:
        reader = csv.DictReader(f)
        eval_rows = list(reader)

    # Double-check: exclude gallery frames if still present
    gallery_paths = set()
    for paths in wl_json["gallery"].values():
        gallery_paths.update(paths)
    orig_len = len(eval_rows)
    eval_rows = [r for r in eval_rows if r["frame_path"] not in gallery_paths]
    excluded = orig_len - len(eval_rows)
    if excluded > 0:
        print(f"  (additionally excluded {excluded} gallery frames)")
    print(f"Evaluation frames: {len(eval_rows)}\n")

    # Process each frame
    os.makedirs(out_dir, exist_ok=True)
    decisions_path = os.path.join(out_dir, f"{input_mode}_{mode}_decisions.csv")

    decision_fields = [
        "frame_path", "subject_id", "is_watchlist", "detected",
        "det_iou", "top1_id", "top1_score", "alert", "correct_alert",
        "latency_ms"
    ]

    total_time = 0.0
    n_processed = 0

    with open(decisions_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=decision_fields)
        writer.writeheader()

        for i, row in enumerate(eval_rows):
            t_start = time.time()

            frame_path = row["frame_path"]
            subject_id = row["subject_id"]
            is_watchlist = 1 if subject_id in watchlist_ids else 0

            # Build GT bbox from eye coordinates (if available)
            gt_bbox = None
            try:
                lx = int(row["left_eye_x"])
                ly = int(row["left_eye_y"])
                rx = int(row["right_eye_x"])
                ry = int(row["right_eye_y"])
                gt_bbox = eye_coords_to_bbox(lx, ly, rx, ry)
            except (ValueError, KeyError):
                pass

            # Load frame
            img = cv2.imread(frame_path)
            if img is None:
                decision = {
                    "frame_path": frame_path,
                    "subject_id": subject_id,
                    "is_watchlist": is_watchlist,
                    "detected": 0,
                    "det_iou": 0.0,
                    "top1_id": "",
                    "top1_score": 0.0,
                    "alert": 0,
                    "correct_alert": 0,
                    "latency_ms": 0.0,
                }
                writer.writerow(decision)
                continue

            detected = 0
            det_iou = 0.0
            top1_id = ""
            top1_score = 0.0
            alert = 0
            correct_alert = 0

            if input_mode == "gt":
                # ── GT mode: align directly from eye landmarks ──
                try:
                    lx = int(row["left_eye_x"])
                    ly = int(row["left_eye_y"])
                    rx = int(row["right_eye_x"])
                    ry = int(row["right_eye_y"])
                    embedding, aligned_crop = gt_align_and_embed(
                        img, (lx, ly), (rx, ry))
                    if embedding is not None:
                        detected = 1
                        det_iou = 1.0  # using ground truth
                        top1_id, top1_score = match_to_watchlist(
                            embedding, templates)
                        if threshold is not None and top1_score >= threshold:
                            alert = 1
                            if is_watchlist and top1_id == subject_id:
                                correct_alert = 1

                        # Debug: save first N crops
                        if debug_gt and n_processed < 20:
                            dbg_dir = os.path.join(out_dir, "debug_gt_crops")
                            os.makedirs(dbg_dir, exist_ok=True)
                            fname = os.path.basename(frame_path)
                            # Save aligned crop
                            cv2.imwrite(
                                os.path.join(dbg_dir, f"{n_processed:04d}_aligned_{fname}"),
                                aligned_crop)
                            # Save frame with eye landmarks drawn
                            vis = img.copy()
                            cv2.circle(vis, (lx, ly), 3, (0, 255, 0), -1)
                            cv2.circle(vis, (rx, ry), 3, (0, 0, 255), -1)
                            # Draw approximate bbox from eyes
                            if gt_bbox is not None:
                                cv2.rectangle(vis,
                                              (gt_bbox[0], gt_bbox[1]),
                                              (gt_bbox[2], gt_bbox[3]),
                                              (255, 0, 0), 2)
                            h_vis, w_vis = vis.shape[:2]
                            scale = 640 / max(h_vis, w_vis)
                            vis_small = cv2.resize(
                                vis, (int(w_vis * scale), int(h_vis * scale)))
                            cv2.imwrite(
                                os.path.join(dbg_dir, f"{n_processed:04d}_frame_{fname}"),
                                vis_small)
                except (ValueError, KeyError):
                    pass  # no valid eye coords → detected stays 0
            else:
                # ── Detector mode: existing SCRFD pipeline ──
                dets = detect_and_embed(img)

                if dets:
                    # Compute IoU of each detection to GT (if available)
                    oracle_det = None
                    oracle_iou = -1.0
                    if gt_bbox is not None:
                        for d in dets:
                            iou = compute_iou(gt_bbox, d["bbox"])
                            if iou > oracle_iou:
                                oracle_iou = iou
                                oracle_det = d

                    # Largest-bbox detection (realistic CCTV mode)
                    largest_det = max(dets, key=lambda d:
                                      (d["bbox"][2] - d["bbox"][0]) *
                                      (d["bbox"][3] - d["bbox"][1]))

                    # Select detection based on mode
                    if selection_mode == "oracle" and gt_bbox is not None:
                        best_det = oracle_det
                        det_iou = oracle_iou
                    else:
                        best_det = largest_det
                        # Compute IoU of the largest det vs GT
                        if gt_bbox is not None:
                            det_iou = compute_iou(gt_bbox, largest_det["bbox"])
                        else:
                            det_iou = -1.0

                    if best_det is not None:
                        detected = 1
                        top1_id, top1_score = match_to_watchlist(
                            best_det["embedding"], templates)

                        if threshold is not None and top1_score >= threshold:
                            alert = 1
                            if is_watchlist and top1_id == subject_id:
                                correct_alert = 1

            latency = (time.time() - t_start) * 1000
            total_time += latency
            n_processed += 1

            decision = {
                "frame_path": frame_path,
                "subject_id": subject_id,
                "is_watchlist": is_watchlist,
                "detected": detected,
                "det_iou": f"{det_iou:.4f}",
                "top1_id": top1_id,
                "top1_score": f"{top1_score:.6f}",
                "alert": alert,
                "correct_alert": correct_alert,
                "latency_ms": f"{latency:.1f}",
            }
            writer.writerow(decision)

            if (i + 1) % 100 == 0 or (i + 1) == len(eval_rows):
                avg_lat = total_time / n_processed if n_processed else 0
                print(f"  [{i+1}/{len(eval_rows)}] "
                      f"avg latency: {avg_lat:.0f} ms/frame")

    print(f"\nSaved: {decisions_path}")
    print(f"Total: {n_processed} frames, "
          f"avg latency: {total_time/max(n_processed,1):.0f} ms/frame")


def main():
    ap = argparse.ArgumentParser(
        description="ChokePoint end-to-end pipeline runner.")
    ap.add_argument("--mode", choices=["val", "test"], required=True)
    ap.add_argument("--thresholds", default=None,
                    help="Path to thresholds.json (required for test)")
    ap.add_argument("--selection_mode", choices=["oracle", "largest"],
                    default="largest",
                    help="Detection selection: oracle (IoU to GT) or "
                         "largest (largest bbox area, default)")
    ap.add_argument("--input_mode", choices=["detector", "gt"],
                    default="detector",
                    help="Input mode: detector (SCRFD, default) or "
                         "gt (ground-truth crop, skip detection)")
    ap.add_argument("--debug_gt", type=int, default=0,
                    help="Save debug GT crop visualisations (first 20 frames)")
    ap.add_argument("--split_dir", default="data/chokepoint/splits")
    ap.add_argument("--out_dir", default="results/chokepoint")
    args = ap.parse_args()

    split_dir = (args.split_dir if os.path.isabs(args.split_dir)
                 else os.path.join(project_dir, args.split_dir))
    out_dir = (args.out_dir if os.path.isabs(args.out_dir)
               else os.path.join(project_dir, args.out_dir))

    # Load threshold
    threshold = None
    if args.mode == "test":
        if args.thresholds is None:
            print("ERROR: --thresholds required for test mode")
            sys.exit(1)
        th_path = (args.thresholds if os.path.isabs(args.thresholds)
                   else os.path.join(project_dir, args.thresholds))
        with open(th_path) as f:
            th = json.load(f)
        threshold = th["threshold"]
        print(f"Using frozen threshold: {threshold:.6f}")
    else:
        # VAL mode: no threshold → record all scores, tune later
        threshold = None
        print("VAL mode: recording raw scores (no threshold applied)")

    watchlist_path = os.path.join(out_dir, f"watchlist_{args.mode}.json")
    if not os.path.exists(watchlist_path):
        print(f"ERROR: Watchlist not found: {watchlist_path}")
        sys.exit(1)

    run_pipeline(args.mode, threshold, split_dir, out_dir, watchlist_path,
                 selection_mode=args.selection_mode,
                 input_mode=args.input_mode,
                 debug_gt=bool(args.debug_gt))


if __name__ == "__main__":
    main()
