import numpy as np

def apply_sanity_filters(boxes, scores, min_side=8, max_ar=2.5, img_shape=None):
    """
    Filter boxes based on geometric sanity checks.
    
    Args:
        boxes: List of [x1, y1, x2, y2]
        scores: List of float scores
        min_side: Minimum width or height in pixels.
        max_ar: Maximum aspect ratio (longer_side / shorter_side).
        img_shape: (h, w) validation to clamp boxes (optional).
    
    Returns:
        (filtered_boxes, filtered_scores)
    """
    if not boxes:
        return [], []
        
    kept_boxes = []
    kept_scores = []
    
    img_h, img_w = img_shape if img_shape else (None, None)
    
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        
        # Clamp if image shape provided
        if img_h is not None and img_w is not None:
            x1 = max(0, min(x1, img_w - 1))
            y1 = max(0, min(y1, img_h - 1))
            x2 = max(0, min(x2, img_w - 1))
            y2 = max(0, min(y2, img_h - 1))
            
        w = x2 - x1
        h = y2 - y1
        
        # Min side check
        if w < min_side or h < min_side:
            continue
            
        # Aspect ratio check
        # Avoid division by zero
        if w == 0 or h == 0:
            continue
            
        ar = max(w / h, h / w)
        if ar > max_ar:
            continue
            
        kept_boxes.append([x1, y1, x2, y2])
        kept_scores.append(score)
        
    return kept_boxes, kept_scores

def apply_size_aware_threshold(boxes, scores, base_threshold, small_area_px=1024, small_conf_delta=0.05, min_threshold_floor=0.1):
    """
    Apply confidence thresholding where small faces get a slightly lower threshold.
    
    Args:
        boxes: List of [x1, y1, x2, y2]
        scores: List of float scores
        base_threshold: The nominal sweeping threshold (T).
        small_area_px: Definition of small face area.
        small_conf_delta: How much to lower threshold for small faces.
        min_threshold_floor: Absolute minimum threshold allowed (0.1).
        
    Returns:
        (filtered_boxes, filtered_scores)
    """
    if not boxes:
        return [], []
        
    kept_boxes = []
    kept_scores = []
    
    for box, score in zip(boxes, scores):
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        area = w * h
        
        required_thresh = base_threshold
        
        if area < small_area_px:
            required_thresh = max(min_threshold_floor, base_threshold - small_conf_delta)
            
        # Logic: Never allow threshold to go below 0.1
        # The prompt says: "Never allow threshold to go below 0.1" which acts as a floor for the *calculated* threshold.
        # But also if base_threshold itself is 0.2, (0.2-0.05) is 0.15 which is > 0.1.
        
        if score >= required_thresh:
            kept_boxes.append(box)
            kept_scores.append(score)
            
    return kept_boxes, kept_scores
