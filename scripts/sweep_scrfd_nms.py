import os
import sys
import csv
import json
import argparse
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
OUTPUT_CSV = os.path.join(parent_dir, "results/scrfd_nms_sweep.csv")
BEST_JSON = os.path.join(parent_dir, "results/scrfd_nms_best.json")

def main():
    parser = argparse.ArgumentParser(description="SCRFD NMS IoU Sweep")
    parser.add_argument("--split", type=str, default="all", choices=["val", "test", "all"],
                        help="Which split to evaluate (default: all)")
    args = parser.parse_args()

    print(f"starting scrfd nms iou sweep")
    print(f"images: {IMG_DIR}")
    print(f"split: {args.split}")
    
    output_csv = OUTPUT_CSV.replace(".csv", f"_{args.split}.csv")
    best_json = BEST_JSON.replace(".json", f"_{args.split}.json")
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    img_paths = load_split_images(args.split, IMG_DIR, SPLITS_DIR)
    ground_truth = load_ground_truth(GT_PATH)
    print(f"loaded gt for {len(ground_truth)} images")
    print(f"evaluating on {len(img_paths)} images")
    
    print(f"Detailed CSV: {output_csv}")
    print(f"JSON Summary: {best_json}")

    nms_variants = [0.30, 0.40, 0.50]
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    
    all_results = []
    
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "nms_iou", "threshold", "TP", "FP", "FN", "Precision", "Recall", "F1", "Avg_IoU"
        ])
        
        for nms_iou in nms_variants:
            print(f"\nevaluating nms iou: {nms_iou}")
            for thresh in thresholds:
                print(f"   > Threshold: {thresh}...", end="\r")
                
                # Pass both nms_threshold and threshold
                detect_fn = partial(scrfd.detect_faces, threshold=thresh, nms_threshold=nms_iou)
                
                metrics = evaluate_detector(detect_fn, img_paths, ground_truth, IMG_DIR)
                
                row = {
                    "nms_iou": nms_iou,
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
                    row["nms_iou"], row["threshold"],
                    row["TP"], row["FP"], row["FN"],
                    round(row["Precision"], 4), round(row["Recall"], 4), round(row["F1"], 4),
                    round(row["Avg_IoU"], 4)
                ])
                f.flush()
                all_results.append(row)
            print(f"   done with nms {nms_iou}.                                ")

    print("\\nanalyzing best nms config...")
    
    candidates = [r for r in all_results if r["Precision"] >= 0.98]
    if candidates:
        best_config = max(candidates, key=lambda x: x["Recall"])
    else:
        print("warning: no config satisfied precision >= 0.98")
        best_config = max(all_results, key=lambda x: x["Precision"]) if all_results else None

    # Baseline: Default NMS (usually 0.4)
    # We explicitly test 0.4, so we can use that as baseline
    baseline_candidates = [r for r in candidates if r["nms_iou"] == 0.40]
    if not baseline_candidates and candidates: # Fallback if 0.4 doesn't meet criteria
         baseline_candidates = [r for r in all_results if r["nms_iou"] == 0.40]
         
    if baseline_candidates:
        # Best recall for baseline NMS
        baseline_best = max(baseline_candidates, key=lambda x: x["Recall"])
        # Check precision again to be sure (it might be in candidates list or separate)
        # Actually if we filter by candidates first, we guarantee precision >= 0.98
        # If fallback, we just take max precision or something.
        pass
    else:
        baseline_best = None

    summary = {
        "best_variant": best_config["nms_iou"] if best_config else None,
        "best_threshold": best_config["threshold"] if best_config else None,
        "best_recall": best_config["Recall"] if best_config else 0.0,
        "precision_at_best": best_config["Precision"] if best_config else 0.0,
        "rule": "max recall subject to precision >= 0.98"
    }

    with open(best_json, "w") as f:
        json.dump(summary, f, indent=4)
        
    print("\n" + "="*50)
    print(f"Overall Best NMS Config:")
    print(f"  NMS IoU    : {summary['best_variant']}")
    print(f"  Threshold  : {summary['best_threshold']}")
    print(f"  Precision  : {summary['precision_at_best']:.4f}")
    print(f"  Recall     : {summary['best_recall']:.4f}")
    
    if baseline_best and baseline_best["Precision"] >= 0.98:
         print("\nBaseline (NMS 0.40) Best:")
         print(f"  Threshold  : {baseline_best['threshold']}")
         print(f"  Recall     : {baseline_best['Recall']:.4f}")
    else:
         print(f"\nBaseline (NMS 0.40): Did not meet Precision >= 0.98 (or not run?)")
         
    print("="*50)
    print(f"Detailed CSV: {output_csv}")
    print(f"JSON Summary: {best_json}")

if __name__ == "__main__":
    main()
