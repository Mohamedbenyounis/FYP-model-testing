import os
import sys
import json
import argparse
import cv2
import numpy as np
from glob import glob
from functools import partial

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from detectors import scrfd
from utils.evaluation import evaluate_detector, load_ground_truth

IMG_DIR = os.path.join(parent_dir, "data/test_frames")
GT_PATH = os.path.join(parent_dir, "wider_face_val_bbx_gt.txt")
SPLITS_DIR = os.path.join(parent_dir, "splits")
OUTPUT_JSON = os.path.join(parent_dir, "results/final_eval_test.json")

def apply_nms(boxes, scores, score_threshold, nms_threshold):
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
            final_boxes.append(boxes[int(idx)])
            
    return final_boxes

def detect_multiscale(img, scale_mode, threshold, nms_threshold=0.4):
    scales = [1.0]
    if scale_mode == "pyr_1.0_0.75":
        scales.append(0.75)
    elif scale_mode == "pyr_1.0_0.50":
        scales.append(0.50)
    
    all_boxes = []
    all_scores = []
    
    for s in scales:
        if s == 1.0:
            b, s_scores = scrfd.detect_faces(img, threshold=threshold, nms_threshold=nms_threshold, return_scores=True)
            all_boxes.extend(b)
            all_scores.extend(s_scores)
        else:
            h, w = img.shape[:2]
            new_size = (int(w * s), int(h * s))
            scaled_img = cv2.resize(img, new_size)
            
            b, s_scores = scrfd.detect_faces(scaled_img, threshold=threshold, nms_threshold=nms_threshold, return_scores=True)
            
            inv_s = 1.0 / s
            b_np = np.array(b, dtype=np.float32)
            if b_np.size > 0:
                b_np = b_np * inv_s
                b_orig = b_np.astype(int).tolist()
                all_boxes.extend(b_orig)
                all_scores.extend(s_scores)
            
    final_boxes = apply_nms(all_boxes, all_scores, score_threshold=threshold, nms_threshold=nms_threshold)
    return final_boxes

def load_split(split_name):
    """Load image list from split file."""
    split_file = os.path.join(SPLITS_DIR, f"{split_name}.txt")
    if not os.path.exists(split_file):
        print(f"split file not found: {split_file}")
        print("   run: python scripts/make_splits.py")
        sys.exit(1)
        
    with open(split_file, "r") as f:
        rel_paths = [line.strip() for line in f if line.strip()]
        
    # Convert to absolute paths
    abs_paths = [os.path.join(IMG_DIR, p) for p in rel_paths]
    return abs_paths

def main():
    parser = argparse.ArgumentParser(description="Run final evaluation on test split.")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test", "all"],
                        help="Which split to evaluate (default: test)")
    parser.add_argument("--detector", type=str, default="scrfd", help="Detector to use (default: scrfd)")
    parser.add_argument("--scale_mode", type=str, default="single_1.0",
                        choices=["single_1.0", "pyr_1.0_0.75", "pyr_1.0_0.50"],
                        help="Scale mode (default: single_1.0)")
    parser.add_argument("--threshold", type=float, default=0.50, help="Confidence threshold (default: 0.50)")
    parser.add_argument("--nms_iou", type=float, default=0.4, help="NMS IoU threshold (default: 0.4)")
    args = parser.parse_args()
    
    print(f"running final eval on '{args.split}' split")
    print(f"   detector   : {args.detector}")
    print(f"   scale mode : {args.scale_mode}")
    print(f"   threshold  : {args.threshold}")
    print(f"   nms iou    : {args.nms_iou}")
    
    output_json = OUTPUT_JSON.replace(".json", f"_{args.split}.json")
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    
    # load ground truth
    ground_truth = load_ground_truth(GT_PATH)
    print(f"loaded gt for {len(ground_truth)} images")
    
    # Load image list based on split
    if args.split == "all":
        img_paths = sorted(glob(f"{IMG_DIR}/**/*.jpg", recursive=True))
    else:
        img_paths = load_split(args.split)
        
    print(f"evaluating on {len(img_paths)} images")
    
    # Setup detector
    detect_fn = partial(detect_multiscale, scale_mode=args.scale_mode, threshold=args.threshold, nms_threshold=args.nms_iou)
    
    # Evaluate
    metrics = evaluate_detector(detect_fn, img_paths, ground_truth, IMG_DIR)
    
    # Build result
    result = {
        "split_used": args.split,
        "config_used": {
            "detector": args.detector,
            "scale_mode": args.scale_mode,
            "threshold": args.threshold,
            "nms_iou": args.nms_iou
        },
        "image_count": len(img_paths),
        "TP": metrics["TP"],
        "FP": metrics["FP"],
        "FN": metrics["FN"],
        "Precision": round(metrics["Precision"], 4),
        "Recall": round(metrics["Recall"], 4),
        "F1": round(metrics["F1"], 4),
        "Avg_IoU": round(metrics["Avg_IoU"], 4)
    }
    
    with open(output_json, "w") as f:
        json.dump(result, f, indent=4)
    
    print("\n" + "="*50)
    print("FINAL RESULTS")
    print("="*50)
    print(f"  TP        : {result['TP']}")
    print(f"  FP        : {result['FP']}")
    print(f"  FN        : {result['FN']}")
    print(f"  Precision : {result['Precision']:.4f}")
    print(f"  Recall    : {result['Recall']:.4f}")
    print(f"  F1        : {result['F1']:.4f}")
    print(f"  Avg IoU   : {result['Avg_IoU']:.4f}")
    print("="*50)
    print(f"saved to {output_json}")

if __name__ == "__main__":
    main()
