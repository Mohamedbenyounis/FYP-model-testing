import os
import cv2
import time
from utils.metrics import compute_iou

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

def evaluate_detector(detect_fn, img_paths, ground_truth, dataset_root):
    """
    Evaluates a detector function over the dataset.
    detect_fn: callable that takes (image) and returns list of boxes [x1, y1, x2, y2]
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_iou = 0
    total_iou_count = 0

    # Ensure deterministic ordering if not already sorted, but caller usually passes sorted
    for path in img_paths:
        # Relpath logic
        filename = os.path.relpath(path, start=dataset_root).replace("\\", "/")
        
        gt_boxes = ground_truth.get(filename, [])
        if not gt_boxes:
            continue
            
        img = cv2.imread(path)
        if img is None:
            continue

        pred_boxes = detect_fn(img)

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
