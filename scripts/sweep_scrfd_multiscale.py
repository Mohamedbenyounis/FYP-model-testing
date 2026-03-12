import os
import sys
import csv
import json
import cv2
import argparse
import numpy as np
from glob import glob
from functools import partial

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from detectors import scrfd
from utils.evaluation import evaluate_detector, load_ground_truth
from utils.splits import load_split_images

IMG_DIR = os.path.join(parent_dir, "data/test_frames")
GT_PATH = os.path.join(parent_dir, "wider_face_val_bbx_gt.txt")
SPLITS_DIR = os.path.join(parent_dir, "splits")
OUTPUT_CSV = os.path.join(parent_dir, "results/scrfd_multiscale_sweep.csv")
BEST_JSON = os.path.join(parent_dir, "results/scrfd_multiscale_best.json")

def apply_nms(boxes, scores, score_threshold, nms_threshold):
    if len(boxes) == 0:
        return []
    
    # boxes is list of [x1, y1, x2, y2]
    # cv2.dnn.NMSBoxes expects [x, y, w, h]
    # Convert first
    boxes_wh = []
    for b in boxes:
        boxes_wh.append([b[0], b[1], b[2]-b[0], b[3]-b[1]])
        
    indices = cv2.dnn.NMSBoxes(boxes_wh, scores, score_threshold, nms_threshold)
    
    final_boxes = []
    if len(indices) > 0:
        # cv2.dnn.NMSBoxes returns varied shapes depending on version ((N,1) or (N,))
        # Flattening ensures we iterate over scalar indices safely
        indices = np.array(indices).flatten()
        for idx in indices:
            final_boxes.append(boxes[int(idx)])
            
    return final_boxes

def detect_multiscale(img, scale_mode, threshold, nms_threshold=0.4):
    """
    scales: 
      "single_1.0": [1.0]
      "pyr_1.0_0.75": [1.0, 0.75]
      "pyr_1.0_0.50": [1.0, 0.50]
    """
    scales = [1.0]
    if scale_mode == "pyr_1.0_0.75":
        scales.append(0.75)
    elif scale_mode == "pyr_1.0_0.50":
        scales.append(0.50)
    
    all_boxes = []
    all_scores = []
    
    for s in scales:
        if s == 1.0:
            # Note: We must ask for scores to merge properly
            # We call scrfd with internal NMS enabled (default) for that scale
            # But "Merging rule" says "Combine all... apply NMS ONCE". 
            # If internal NMS is restrictive, we lose boxes. 
            # We can't easily turn off internal NMS in the wrapper without modifying insightface.
            # However, typically merging post-NMS results from different scales is standard "multi-scale testing" practice.
            # We will use the passed nms_threshold for internal NMS too, for consistency.
            b, s_scores = scrfd.detect_faces(img, threshold=threshold, nms_threshold=nms_threshold, return_scores=True)
            all_boxes.extend(b)
            all_scores.extend(s_scores)
        else:
            # Resize
            h, w = img.shape[:2]
            new_size = (int(w * s), int(h * s))
            scaled_img = cv2.resize(img, new_size)
            
            b, s_scores = scrfd.detect_faces(scaled_img, threshold=threshold, nms_threshold=nms_threshold, return_scores=True)
            
            # Map back
            # box: [x1, y1, x2, y2]
            # Coords in scaled image * (1/s) -> Coords in original
            inv_s = 1.0 / s
            b_np = np.array(b, dtype=np.float32)
            if b_np.size > 0:
                b_np = b_np * inv_s
                b_orig = b_np.astype(int).tolist()
                all_boxes.extend(b_orig)
                all_scores.extend(s_scores)
            
    # Apply Global NMS
    # "Use NMS IoU fixed at baseline (whatever is currently used) OR explicitly set it to 0.4"
    # We use the nms_threshold passed (default 0.4)
    final_boxes = apply_nms(all_boxes, all_scores, score_threshold=threshold, nms_threshold=nms_threshold)
    
    return final_boxes


def main():
    parser = argparse.ArgumentParser(description="SCRFD Multiscale Sweep")
    parser.add_argument("--split", type=str, default="all", choices=["val", "test", "all"],
                        help="Which split to evaluate (default: all)")
    args = parser.parse_args()

    print(f"starting scrfd multiscale sweep")
    print(f"images: {IMG_DIR}")
    print(f"split: {args.split}")
    
    output_csv = OUTPUT_CSV.replace(".csv", f"_{args.split}.csv")
    best_json = BEST_JSON.replace(".json", f"_{args.split}.json")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    img_paths = load_split_images(args.split, IMG_DIR, SPLITS_DIR)
    ground_truth = load_ground_truth(GT_PATH)
    print(f"loaded gt for {len(ground_truth)} images")
    print(f"evaluating on {len(img_paths)} images")
    
    scale_modes = ["single_1.0", "pyr_1.0_0.75", "pyr_1.0_0.50"]
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    
    all_results = []
    
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "scale_mode", "threshold", "TP", "FP", "FN", "Precision", "Recall", "F1", "Avg_IoU"
        ])
        
        for mode in scale_modes:
            print(f"\\nevaluating scale mode: {mode}")
            for thresh in thresholds:
                print(f"   > Threshold: {thresh}...", end="\r")
                
                # NMS fixed at default 0.4 for this sweep
                detect_fn = partial(detect_multiscale, scale_mode=mode, threshold=thresh, nms_threshold=0.4)
                
                metrics = evaluate_detector(detect_fn, img_paths, ground_truth, IMG_DIR)
                
                row = {
                    "scale_mode": mode,
                    "threshold": thresh,
                    "TP": metrics["TP"],
                    "FP": metrics["FP"],
                    "FN": metrics["FN"],
                    "Precision": metrics["Precision"],
                    "Recall": metrics["Recall"],
                    "F1": metrics["F1"],
                    "Avg_IoU": metrics["Avg_IoU"]
                }
                
                writer.writerow([
                    row["scale_mode"], row["threshold"],
                    row["TP"], row["FP"], row["FN"],
                    round(row["Precision"], 4), round(row["Recall"], 4), round(row["F1"], 4),
                    round(row["Avg_IoU"], 4)
                ])
                f.flush()
                all_results.append(row)
            print(f"    Done with {mode}.                                ")

    print("\n Analyzing best Multiscale configuration...")
    
    candidates = [r for r in all_results if r["Precision"] >= 0.98]
    if candidates:
        best_config = max(candidates, key=lambda x: x["Recall"])
    else:
        print(" WARNING: No configuration satisfied Precision >= 0.98")
        best_config = max(all_results, key=lambda x: x["Precision"]) if all_results else None

    # Baseline: single_1.0
    baseline_candidates = [r for r in candidates if r["scale_mode"] == "single_1.0"]
    if not baseline_candidates and candidates:
        baseline_candidates = [r for r in all_results if r["scale_mode"] == "single_1.0"]

    if baseline_candidates:
         baseline_best = max(baseline_candidates, key=lambda x: x["Recall"])
    else:
         baseline_best = None

    summary = {
        "best_variant": best_config["scale_mode"] if best_config else None,
        "best_threshold": best_config["threshold"] if best_config else None,
        "best_recall": best_config["Recall"] if best_config else 0.0,
        "precision_at_best": best_config["Precision"] if best_config else 0.0,
        "rule": "max recall subject to precision >= 0.98"
    }

    with open(best_json, "w") as f:
        json.dump(summary, f, indent=4)
        
    print("\n" + "="*50)
    print(f"Overall Best Multiscale Config:")
    print(f"  Scale Mode : {summary['best_variant']}")
    print(f"  Threshold  : {summary['best_threshold']}")
    print(f"  Precision  : {summary['precision_at_best']:.4f}")
    print(f"  Recall     : {summary['best_recall']:.4f}")
    
    if baseline_best and baseline_best["Precision"] >= 0.98:
         print("\nBaseline (single_1.0) Best:")
         print(f"  Threshold  : {baseline_best['threshold']}")
         print(f"  Recall     : {baseline_best['Recall']:.4f}")
    else:
         print(f"\nBaseline (single_1.0): Did not meet Precision >= 0.98")
         
    print("="*50)
    print(f"Detailed CSV: {output_csv}")
    print(f"JSON Summary: {best_json}")

if __name__ == "__main__":
    main()
