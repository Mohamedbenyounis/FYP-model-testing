import cv2
import numpy as np

def compute_blur_score(image):
    """Compute variance of Laplacian. Lower is blurrier."""
    if image is None: return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

def compute_contrast_score(image):
    """Compute standard deviation of grayscale intensities. Lower is lower contrast."""
    if image is None: return 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.std()

def is_touching_boundary(box, img_w, img_h, epsilon=2):
    """Check if box touches image boundary."""
    x1, y1, x2, y2 = box
    if x1 <= epsilon or y1 <= epsilon: return True
    if x2 >= img_w - epsilon or y2 >= img_h - epsilon: return True
    return False

def assign_slice_label(image, box, gt_count=0):
    """
    Assign a heuristic slice label to an error (FP box or FN GT box).
    Priorities: Crowd > Occlusion/Boundary > Small > Blur > Low Contrast > Other
    """
    h, w = image.shape[:2]
    
    # 1. Crowd
    if gt_count >= 10:
        return "crowd"
        
    # 2. Occlusion / Boundary
    if is_touching_boundary(box, w, h):
        return "occlusion_or_partial"
        
    # 3. Small Face (Area < 30x30 = 900)
    box_w = box[2] - box[0]
    box_h = box[3] - box[1]
    area = box_w * box_h
    if area < 900: 
        return "small_face"
        
    # 4. Blur (Var of Laplacian < 100)
    # Calculate only if not small, as small faces are often "blurry" just due to resolution
    blur_score = compute_blur_score(image)
    if blur_score < 100:
        return "blur"
        
    # 5. Low Contrast (StdDev < 40)
    contrast_score = compute_contrast_score(image)
    if contrast_score < 40:
        return "low_contrast"
        
    return "other"
    
def draw_boxes(image, pred_boxes=None, gt_boxes=None):
    """Draw GT (Green) and Pred (Red) boxes on image."""
    img_copy = image.copy()
    
    # Draw GT in Green
    if gt_boxes:
        for box in gt_boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            # Label
            target = box[:4]
            cv2.putText(img_copy, "GT", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
    # Draw Pred in Red
    if pred_boxes:
        for box in pred_boxes:
            x1, y1, x2, y2 = map(int, box[:4])
            # Assuming score is at index 4 if available
            score = box[4] if len(box) > 4 else 0.0
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(img_copy, f"{score:.2f}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            
    return img_copy
