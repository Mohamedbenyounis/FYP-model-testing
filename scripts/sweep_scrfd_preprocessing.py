import os
import sys
import time
import cv2
import csv
import json
import argparse
from glob import glob
from functools import partial

# Add parent directory to path so we can import from detectors and utils
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from detectors import scrfd
from utils.metrics import compute_iou
from utils.preprocess import preprocess_image
from utils.splits import load_split_images

IMG_DIR = os.path.join(parent_dir, "data/test_frames")
GT_PATH = os.path.join(parent_dir, "wider_face_val_bbx_gt.txt")
SPLITS_DIR = os.path.join(parent_dir, "splits")
OUTPUT_CSV = os.path.join(parent_dir, "results/scrfd_preprocess_sweep.csv")
BEST_JSON = os.path.join(parent_dir, "results/scrfd_preprocess_best.json")

def load_ground_truth(gt_path):
    with open(gt_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    ground_truth = {}
    i = 0
    while i < len(lines):
        filename = lines[i]
        i += 1
        face_count = int(lines[i])
        i += 1

        boxes = []
        for _ in range(face_count):
            x, y, w, h, *_ = map(int, lines[i].split())
            boxes.append([x, y, x + w, y + h])
            i += 1

        ground_truth[filename] = boxes
    return ground_truth

def evaluate_model_with_preprocess(detect_fn, preprocess_mode, img_paths, ground_truth):
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_iou = 0
    total_iou_count = 0

    for path in img_paths:
        filename = os.path.relpath(path, start=IMG_DIR).replace("\\", "/")
        img = cv2.imread(path)
        if img is None:
            continue

        gt_boxes = ground_truth.get(filename, [])
        if not gt_boxes:
            continue

        # Apply preprocessing
        processed_img = preprocess_image(img, mode=preprocess_mode)
        
        # Inference
        pred_boxes = detect_fn(processed_img)

        matched_gt = set()
        for pred in pred_boxes:
            best_iou = 0
            best_idx = -1
            for j, gt in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                iou = compute_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            if best_iou >= 0.5:
                total_tp += 1
                matched_gt.add(best_idx)
                total_iou += best_iou
                total_iou_count += 1
            else:
                total_fp += 1

        total_fn += len(gt_boxes) - len(matched_gt)

    precision = total_tp / (total_tp + total_fp + 1e-5)
    recall = total_tp / (total_tp + total_fn + 1e-5)
    f1 = 2 * precision * recall / (precision + recall + 1e-5)
    avg_iou = total_iou / total_iou_count if total_iou_count else 0
    
    return {
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Avg_IoU": avg_iou
    }

def main():
    parser = argparse.ArgumentParser(description="SCRFD Preprocessing Sweep")
    parser.add_argument("--split", type=str, default="all", choices=["val", "test", "all"],
                        help="Which split to evaluate (default: all)")
    args = parser.parse_args()

    print(f"starting scrfd preprocessing sweep")
    print(f"images: {IMG_DIR}")
    print(f"gt: {GT_PATH}")
    print(f"split: {args.split}")
    
    output_csv = OUTPUT_CSV.replace(".csv", f"_{args.split}.csv")
    best_json = BEST_JSON.replace(".json", f"_{args.split}.json")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    img_paths = load_split_images(args.split, IMG_DIR, SPLITS_DIR)
    ground_truth = load_ground_truth(GT_PATH)
    print(f"loaded gt for {len(ground_truth)} images")
    print(f"evaluating on {len(img_paths)} images")
    
    preprocess_variants = ["none", "clahe", "gamma_0.7", "gamma_1.3"]
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    
    all_results = []
    
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "preprocess", "threshold", "TP", "FP", "FN", "Precision", "Recall", "F1", "Avg_IoU"
        ])
        
        for p_mode in preprocess_variants:
            print(f"\nevaluating preprocessing: {p_mode.upper()}")
            for thresh in thresholds:
                print(f"   > Threshold: {thresh}...", end="\r")
                
                # Setup detector with specific threshold
                detect_fn = partial(scrfd.detect_faces, threshold=thresh)
                
                metrics = evaluate_model_with_preprocess(detect_fn, p_mode, img_paths, ground_truth)
                
                row = {
                    "preprocess": p_mode,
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
                    row["preprocess"], row["threshold"],
                    row["TP"], row["FP"], row["FN"],
                    round(row["Precision"], 4), round(row["Recall"], 4), round(row["F1"], 4),
                    round(row["Avg_IoU"], 4)
                ])
                f.flush()
                all_results.append(row)
                
            print(f"   ✅ Done with {p_mode}.                                ")

    print("\n🔎 Analyzing best configurations...")
    
    # Strategy: For each preprocess variant, find best threshold (Recall max s.t. Precision >= 0.98)
    # Then compare best of each variant to find overall best.
    
    best_overall_config = None
    baseline_config = None
    
    # Filter candidates with Precision >= 0.98
    candidates = [r for r in all_results if r["Precision"] >= 0.98]
    
    if not candidates:
        print("⚠️ WARNING: No configuration satisfied Precision >= 0.98")
        if all_results:
             # Fallback to max precision if requirement not met (or could be empty)
             best_overall_config = max(all_results, key=lambda x: x["Precision"])
    else:
        # Find global best
        best_overall_config = max(candidates, key=lambda x: x["Recall"])

    # Find baseline best for summary
    baseline_candidates = [r for r in candidates if r["preprocess"] == "none"]
    if baseline_candidates:
        baseline_config = max(baseline_candidates, key=lambda x: x["Recall"])
    elif candidates:
         # use best overall if valid
         pass 

    final_summary = {
        "best_preprocess": best_overall_config["preprocess"] if best_overall_config else None,
        "best_threshold": best_overall_config["threshold"] if best_overall_config else None,
        "best_recall": best_overall_config["Recall"] if best_overall_config else 0.0,
        "precision_at_best": best_overall_config["Precision"] if best_overall_config else 0.0,
        "rule": "max recall subject to precision >= 0.98"
    }

    with open(best_json, "w") as f:
        json.dump(final_summary, f, indent=4)
        
    print("\n" + "="*50)
    print("🏆 SUMMARY RESULT")
    print("="*50)
    print(f"Overall Best Config:")
    print(f"  Preprocess : {final_summary['best_preprocess']}")
    print(f"  Threshold  : {final_summary['best_threshold']}")
    print(f"  Precision  : {final_summary['precision_at_best']:.4f}")
    print(f"  Recall     : {final_summary['best_recall']:.4f}")
    
    if baseline_config:
        print("\nBaseline ('none') Comparison:")
        print(f"  Threshold  : {baseline_config['threshold']}")
        print(f"  Precision  : {baseline_config['Precision']:.4f}")
        print(f"  Recall     : {baseline_config['Recall']:.4f}")
    else:
        print("\nBaseline ('none'): Failed to meet Precision >= 0.98 criteria.")
        
    print("="*50)
    print(f"Detailed CSV: {output_csv}")
    print(f"JSON Summary: {best_json}")

if __name__ == "__main__":
    main()
