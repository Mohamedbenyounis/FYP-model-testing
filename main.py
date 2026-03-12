import os
import time
import cv2
import csv
import argparse
import json
from glob import glob
from functools import partial
from detectors import haar, mtcnn, scrfd
from utils.metrics import compute_iou

IMG_DIR = "data/test_frames"
GT_PATH = "wider_face_val_bbx_gt.txt"
OUTPUT_CSV = "results/detection_results.csv"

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

def evaluate_model(name, detect_fn, img_paths, ground_truth, print_results=True):
    total_iou = 0
    total_iou_count = 0
    total_gt_faces = 0
    total_detections = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0

    start_time = time.time()
    frame_count = 0

    for path in img_paths:
        filename = os.path.relpath(path, start=IMG_DIR).replace("\\", "/")
        img = cv2.imread(path)
        if img is None:
            continue

        gt_boxes = ground_truth.get(filename, [])
        if not gt_boxes:
            continue

        pred_boxes = detect_fn(img)

        frame_count += 1
        total_gt_faces += len(gt_boxes)
        total_detections += len(pred_boxes)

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

    elapsed = time.time() - start_time
    latency = (elapsed / frame_count * 1000) if frame_count else 0
    fps = frame_count / elapsed if elapsed > 0 else 0

    precision = total_tp / (total_tp + total_fp + 1e-5)
    recall = total_tp / (total_tp + total_fn + 1e-5)
    f1 = 2 * precision * recall / (precision + recall + 1e-5)
    avg_iou = total_iou / total_iou_count if total_iou_count else 0

    if print_results:
        print(f"✅ {name}: F1={f1:.3f} Precision={precision:.3f} Recall={recall:.3f} AvgIoU={avg_iou:.3f} FPS={fps:.2f} Latency={latency:.2f}ms")

    return {
        "Model": name,
        "Frames": frame_count,
        "GT Faces": total_gt_faces,
        "Detections": total_detections,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Avg IoU": avg_iou,
        "FPS": fps,
        "LatencyMs": latency
    }

def run_sweep(img_paths, ground_truth):
    thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    sweep_csv = "results/scrfd_threshold_sweep.csv"
    best_json = "results/scrfd_threshold_best.json"

    print(f"\n🚀 Starting SCRFD threshold sweep: {thresholds}")
    
    results = []
    
    with open(sweep_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Threshold", "TP", "FP", "FN", "Precision", "Recall", "F1", "Avg_IoU"
        ])

        for thresh in thresholds:
            print(f"Testing threshold {thresh}...")
            detect_fn = partial(scrfd.detect_faces, threshold=thresh)
            
            metrics = evaluate_model(f"SCRFD@{thresh}", detect_fn, img_paths, ground_truth, print_results=True)
            
            writer.writerow([
                thresh,
                metrics["TP"], metrics["FP"], metrics["FN"],
                round(metrics["Precision"], 4), round(metrics["Recall"], 4), round(metrics["F1"], 4),
                round(metrics["Avg IoU"], 4)
            ])
            
            f.flush()
            
            results.append({
                "threshold": thresh,
                "precision": metrics["Precision"],
                "recall": metrics["Recall"]
            })
            
    # Find best threshold: max recall subject to precision >= 0.98
    print("\n🔎 Analyzing best threshold...")
    valid_candidates = [r for r in results if r["precision"] >= 0.98]
    
    if not valid_candidates:
        print("⚠️ WARNING: No thresholds found with Precision >= 0.98")
        if results:
             best_result = max(results, key=lambda x: x["precision"])
        else:
             best_result = {"threshold": None, "recall": 0, "precision": 0}
    else:
        best_result = max(valid_candidates, key=lambda x: x["recall"])
        
    summary = {
        "best_threshold": best_result["threshold"],
        "best_recall": best_result["recall"],
        "precision_at_best": best_result["precision"]
    }
    
    with open(best_json, "w") as f:
        json.dump(summary, f, indent=4)
        
    print(f"🏆 Best Result saved to {best_json}: {summary}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", type=str, help="Specific detector to run (Haar, MTCNN, SCRFD)")
    parser.add_argument("--sweep-thresholds", action="store_true", help="Run SCRFD threshold sweep")
    args = parser.parse_args()

    # Load WIDER annotations
    img_paths = sorted(glob(f"{IMG_DIR}/**/*.jpg", recursive=True))
    
    ground_truth = load_ground_truth(GT_PATH)
    print(f"✔️ Loaded ground truth for {len(ground_truth)} images")
    
    os.makedirs("results", exist_ok=True)
    
    if args.sweep_thresholds:
        run_sweep(img_paths, ground_truth)
        return

    # Normal Evaluation
    detectors = {
        "Haar": haar.detect_faces,
        "MTCNN": mtcnn.detect_faces,
        "SCRFD": scrfd.detect_faces
    }
    
    detectors_to_run = detectors
    if args.detector:
        key = [k for k in detectors if k.lower() == args.detector.lower()]
        if key:
            detectors_to_run = {key[0]: detectors[key[0]]}
        else:
            print(f"Error: Detector {args.detector} not found.")
            return

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "Frames", "GT Faces", "Detections",
            "TP", "FP", "FN", "Precision", "Recall", "F1",
            "Avg IoU", "FPS", "LatencyMs"
        ])

        for name, detect_fn in detectors_to_run.items():
            print(f"\n▶ Evaluating {name}...")
            metrics = evaluate_model(name, detect_fn, img_paths, ground_truth)
            
            writer.writerow([
                metrics["Model"], metrics["Frames"], metrics["GT Faces"], metrics["Detections"],
                metrics["TP"], metrics["FP"], metrics["FN"],
                round(metrics["Precision"], 4), round(metrics["Recall"], 4), round(metrics["F1"], 4),
                round(metrics["Avg IoU"], 4), round(metrics["FPS"], 2), round(metrics["LatencyMs"], 2)
            ])

if __name__ == "__main__":
    main()
