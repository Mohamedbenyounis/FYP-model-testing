import os
import time
import cv2
import csv
from glob import glob
from detectors import haar, mtcnn, scrfd
from utils.metrics import compute_iou, compute_precision_recall_f1

IMG_DIR = "data/test_frames"
GT_PATH = "wider_face_val_bbx_gt.txt"
OUTPUT_CSV = "results/detection_results.csv"

# Load WIDER annotations
img_paths = glob(f"{IMG_DIR}/**/*.jpg", recursive=True)

with open(GT_PATH, 'r') as f:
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

print(f"✔️ Loaded ground truth for {len(ground_truth)} images")
print("📂 Example GT keys:", list(ground_truth.keys())[:5])

# Detector Setup
detectors = {
    "Haar": haar.detect_faces,
    "MTCNN": mtcnn.detect_faces,
    "SCRFD": scrfd.detect_faces
}

os.makedirs("results", exist_ok=True)
with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Model", "Frames", "GT Faces", "Detections",
        "TP", "FP", "FN", "Precision", "Recall", "F1",
        "Avg IoU", "FPS", "LatencyMs"
    ])

    for name, detect_fn in detectors.items():
        print(f"\n▶ Evaluating {name}...")

        all_pred_boxes = []
        all_gt_boxes = []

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

            all_pred_boxes.append(pred_boxes)
            all_gt_boxes.append(gt_boxes)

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

        print(f"✅ {name}: F1={f1:.3f} Precision={precision:.3f} Recall={recall:.3f} AvgIoU={avg_iou:.3f} FPS={fps:.2f} Latency={latency:.2f}ms")

        writer.writerow([
            name, frame_count, total_gt_faces, total_detections,
            total_tp, total_fp, total_fn,
            round(precision, 4), round(recall, 4), round(f1, 4),
            round(avg_iou, 4), round(fps, 2), round(latency, 2)
        ])
