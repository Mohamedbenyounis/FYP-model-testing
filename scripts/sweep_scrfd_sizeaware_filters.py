import os
import sys
import csv
import json
import cv2
import argparse
import numpy as np
from glob import glob
from functools import partial

# Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from detectors import scrfd
from utils.evaluation import evaluate_detector, load_ground_truth
from utils.postprocess import apply_sanity_filters, apply_size_aware_threshold
from utils.splits import load_split_images

IMG_DIR = os.path.join(parent_dir, "data/test_frames")
GT_PATH = os.path.join(parent_dir, "wider_face_val_bbx_gt.txt")
SPLITS_DIR = os.path.join(parent_dir, "splits")
OUTPUT_CSV = os.path.join(parent_dir, "results/scrfd_sizeaware_filters_sweep.csv")
BEST_JSON = os.path.join(parent_dir, "results/scrfd_sizeaware_filters_best.json")

def apply_nms(boxes, scores, score_threshold, nms_threshold):
    """
    Standard NMS. 
    Note: score_threshold here acts as a secondary filter, but we usually 
    handle filtering before this. We'll pass min(thresholds) or 0.0 to let NMS see all survivors.
    """
    if len(boxes) == 0:
        return []
    
    boxes_wh = []
    for b in boxes:
        boxes_wh.append([b[0], b[1], b[2]-b[0], b[3]-b[1]])
        
    indices = cv2.dnn.NMSBoxes(boxes_wh, scores, score_threshold, nms_threshold)
    
    final_boxes = []
    if len(indices) > 0:
        indices = np.array(indices).flatten()
        for idx in indices:
            idx = int(idx)
            # Just return boxes, evaluation doesn't strictly need scores unless we want debugging
            final_boxes.append(boxes[idx])
            
    return final_boxes

def detect_advanced(img, threshold, variant):
    """
    variant:
      "baseline": No size-aware, No filters (Standard logic)
      "size_aware": Size-aware on, No filters
      "filters": No size-aware, Filters on
      "size_aware+filters": Both on
    
    We always run multi-scale 1.0 + 0.50.
    """
    
    # 1. Determine "Inference Threshold"
    # To support size-aware (lowering threshold for small faces), we must
    # run the detector with a looser threshold initially to capture those candidates.
    # Base T = threshold
    # If size_aware is ON:
    #   Effective T small = max(0.1, threshold - 0.05)
    #   We need to run detector with min(T, T_small).
    # If size_aware is OFF:
    #   Inference T = threshold
    
    # Actually, simpler: Always run inference at max(0.1, threshold - 0.05) or even just 0.1
    # and then filter in Python. This is safer but slightly slower/more boxes to process.
    # Given SCRFD is fast, we'll try to be reasonably tight.
    
    small_delta = 0.05
    floor_thresh = 0.1
    
    use_size_aware = "size_aware" in variant
    use_filters = "filters" in variant
    
    if use_size_aware:
        # We need candidates down to (threshold - delta)
        inference_thresh = max(floor_thresh, threshold - small_delta)
    else:
        # Standard: just use the threshold
        inference_thresh = threshold
        
    # Multi-scale 1.0 + 0.50 Logic
    scales = [1.0, 0.50]
    all_boxes = []
    all_scores = []
    
    for s in scales:
        if s == 1.0:
            # We must use return_scores=True to perform our own thresholding logic
            b, s_scores = scrfd.detect_faces(img, threshold=inference_thresh, nms_threshold=0.4, return_scores=True)
            all_boxes.extend(b)
            all_scores.extend(s_scores)
        else:
            h, w = img.shape[:2]
            new_size = (int(w * s), int(h * s))
            scaled_img = cv2.resize(img, new_size)
            
            b, s_scores = scrfd.detect_faces(scaled_img, threshold=inference_thresh, nms_threshold=0.4, return_scores=True)
            
            inv_s = 1.0 / s
            b_np = np.array(b, dtype=np.float32)
            if b_np.size > 0:
                b_np = b_np * inv_s
                b_orig = b_np.astype(int).tolist()
                all_boxes.extend(b_orig)
                all_scores.extend(s_scores)
                
    # Now we have candidates.
    
    # 2. Sanity Filters (Precision Guardrail)
    # "Apply sanity filters ... before NMS"
    if use_filters:
        all_boxes, all_scores = apply_sanity_filters(
            all_boxes, all_scores,
            min_side=8,
            max_ar=2.5,
            img_shape=img.shape[:2]
        )
        
    # 3. Size-Aware Thresholding (or Standard Thresholding)
    if use_size_aware:
        all_boxes, all_scores = apply_size_aware_threshold(
            all_boxes, all_scores,
            base_threshold=threshold,
            small_area_px=1024, # 32*32
            small_conf_delta=small_delta,
            min_threshold_floor=floor_thresh
        )
    else:
        # If not using size aware, we effectively relied on `inference_thresh`.
        # BUT: inference_thresh == threshold in this case.
        # However, due to multiscale mapping and potential minimal differences, 
        # let's be strict: Filter any box < threshold. Use standard logic.
        # Usually scrfd.detect_faces does this already. 
        # But since we merged scales, we might have some boxes that barely passed 
        # or we rely on standard NMS 'score_threshold' argument later. 
        # Let's filter manually to be explicit.
        
        filtered_b, filtered_s = [], []
        for bx, sc in zip(all_boxes, all_scores):
            if sc >= threshold:
                filtered_b.append(bx)
                filtered_s.append(sc)
        all_boxes, all_scores = filtered_b, filtered_s

    # 4. Global NMS
    # "Use NMS IoU fixed at baseline (0.4)" - we assume 0.4 from previous experiments.
    # Pass 0.0 as score_threshold to NMS because we already filtered by score above.
    # This prevents NMS from doing double filtering implicitly.
    final_boxes = apply_nms(all_boxes, all_scores, score_threshold=0.0, nms_threshold=0.4)
    
    return final_boxes


def main():
    parser = argparse.ArgumentParser(description="SCRFD Size-Aware + Filters Sweep")
    parser.add_argument("--split", type=str, default="all", choices=["val", "test", "all"],
                        help="Which split to evaluate (default: all)")
    args = parser.parse_args()

    print(f"starting scrfd size-aware + filters sweep")
    print(f"images: {IMG_DIR}")
    print(f"split: {args.split}")
    
    output_csv = OUTPUT_CSV.replace(".csv", f"_{args.split}.csv")
    best_json = BEST_JSON.replace(".json", f"_{args.split}.json")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    img_paths = load_split_images(args.split, IMG_DIR, SPLITS_DIR)
    ground_truth = load_ground_truth(GT_PATH)
    print(f"loaded gt for {len(ground_truth)} images")
    print(f"evaluating on {len(img_paths)} images")
    
    variants = ["baseline", "size_aware", "filters", "size_aware+filters"]
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    
    all_results = []
    
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant", "threshold", "TP", "FP", "FN", "Precision", "Recall", "F1", "Avg_IoU"
        ])
        
        for variant in variants:
            print(f"\n🧪 Evaluating Variant: {variant}")
            for thresh in thresholds:
                print(f"   > Threshold: {thresh}...", end="\r")
                
                detect_fn = partial(detect_advanced, threshold=thresh, variant=variant)
                
                metrics = evaluate_detector(detect_fn, img_paths, ground_truth, IMG_DIR)
                
                row = {
                    "variant": variant,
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
                    row["variant"], row["threshold"],
                    row["TP"], row["FP"], row["FN"],
                    round(row["Precision"], 4), round(row["Recall"], 4), round(row["F1"], 4),
                    round(row["Avg_IoU"], 4)
                ])
                f.flush()
                all_results.append(row)
            print(f"   ✅ Done with {variant}.                                ")

    print("\n🔎 Analyzing best configuration...")
    
    # Rule: Max Recall s.t. Precision >= 0.98
    candidates = [r for r in all_results if r["Precision"] >= 0.98]
    
    if not candidates:
        print("⚠️ WARNING: No configuration satisfied Precision >= 0.98")
        # Fallback to max precision? Or overall best F1? 
        # Usually max precision if constraint fails.
        best_config = max(all_results, key=lambda x: x["Precision"]) if all_results else None
    else:
        best_config = max(candidates, key=lambda x: x["Recall"])
        
    # Baseline comparison (variant="baseline")
    baseline_candidates = [r for r in candidates if r["variant"] == "baseline"]
    if not baseline_candidates and candidates:
         # use fallback if baseline failed req
         baseline_candidates = [r for r in all_results if r["variant"] == "baseline"]
         
    baseline_best = max(baseline_candidates, key=lambda x: x["Recall"]) if baseline_candidates else None

    summary = {
        "best_variant": best_config["variant"] if best_config else None,
        "best_threshold": best_config["threshold"] if best_config else None,
        "best_recall": best_config["Recall"] if best_config else 0.0,
        "precision_at_best": best_config["Precision"] if best_config else 0.0
    }

    with open(best_json, "w") as f:
        json.dump(summary, f, indent=4)
        
    print("\n" + "="*50)
    print(f"Overall Best Config:")
    print(f"  Variant    : {summary['best_variant']}")
    print(f"  Threshold  : {summary['best_threshold']}")
    print(f"  Precision  : {summary['precision_at_best']:.4f}")
    print(f"  Recall     : {summary['best_recall']:.4f}")
    
    if baseline_best:
         print("\nBaseline Best (under same rule):")
         print(f"  Threshold  : {baseline_best['threshold']}")
         print(f"  Precision  : {baseline_best['Precision']:.4f}")
         print(f"  Recall     : {baseline_best['Recall']:.4f}")
    else:
         print("\nBaseline: Could not find valid config (Precision >= 0.98)")
         
    print("="*50)
    print(f"Detailed CSV: {output_csv}")
    print(f"JSON Summary: {best_json}")

if __name__ == "__main__":
    main()
