import numpy as np


# ---- RECOGNITION METRICS ----
# def evaluate_recognition(tp, tn, fp, fn):
#     acc = (tp + tn) / (tp + tn + fp + fn + 1e-5)
#     precision = tp / (tp + fp + 1e-5)
#     recall = tp / (tp + fn + 1e-5)
#     return acc, precision, recall


# ---- DETECTION METRICS ----
def compute_iou(boxA, boxB):
    boxA = boxA.tolist() if hasattr(boxA, "tolist") else boxA
    boxB = boxB.tolist() if hasattr(boxB, "tolist") else boxB

    if len(boxA) < 4 or len(boxB) < 4:
        return 0.0  # Invalid box shape, can't compute IoU

    boxA = boxA[:4]
    boxB = boxB[:4]

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)

    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-5)
    return iou


def compute_precision_recall_f1(all_pred_boxes, all_gt_boxes, iou_thresh=0.5):
    """
    Compute precision, recall, and F1 score for detection.
    
    Args:
        all_pred_boxes: List of lists, where each inner list contains predicted boxes for one image
        all_gt_boxes: List of lists, where each inner list contains ground truth boxes for one image
        iou_thresh: IoU threshold for considering a detection as correct
    
    Returns:
        precision, recall, f1
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0

    for pred_boxes, gt_boxes in zip(all_pred_boxes, all_gt_boxes):
        matched_gt = set()
        
        for pred in pred_boxes:
            best_iou = 0
            best_j = -1
            for j, gt in enumerate(gt_boxes):
                if j in matched_gt:
                    continue
                iou = compute_iou(pred, gt)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= iou_thresh and best_j != -1:
                matched_gt.add(best_j)
                total_tp += 1
            else:
                total_fp += 1
        
        total_fn += len(gt_boxes) - len(matched_gt)

    precision = total_tp / (total_tp + total_fp + 1e-5)
    recall = total_tp / (total_tp + total_fn + 1e-5)
    f1 = 2 * precision * recall / (precision + recall + 1e-5)

    return precision, recall, f1
