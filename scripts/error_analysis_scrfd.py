import os
import sys
import json
import csv
import cv2
import numpy as np
from glob import glob
from collections import defaultdict

# Setup paths
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from detectors import scrfd
from utils.evaluation import load_ground_truth
from utils.metrics import compute_iou
from utils.preprocess import preprocess_image
from utils.error_analysis_helpers import assign_slice_label, draw_boxes

IMG_DIR = os.path.join(parent_dir, "data/test_frames")
GT_PATH = os.path.join(parent_dir, "wider_face_val_bbx_gt.txt")
OUTPUT_ROOT = os.path.join(parent_dir, "results/error_analysis")

CONFIGS = {
    "baseline": {
        "preprocess": "none",
        "scale_mode": "single_1.0",
        "threshold": 0.50
    },
    "best": {
        "preprocess": "none",
        "scale_mode": "pyr_1.0_0.50",
        "threshold": 0.50
    }
}

SLICES = ["small_face", "crowd", "occlusion_or_partial", "low_contrast", "blur", "other"]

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
            # Append score to box [x1, y1, x2, y2, score]
            b = boxes[int(idx)]
            s = scores[int(idx)]
            # Ensure b is a list (scrfd might typically return lists, but if it was ndarray logic elsewhere...)
            if not isinstance(b, list): 
                b = b.tolist()
            final_boxes.append(b + [float(s)])
            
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
            # detect_faces returns boxes as lists of ints. extend them.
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
            
    # Apply Global NMS
    final_boxes = apply_nms(all_boxes, all_scores, score_threshold=threshold, nms_threshold=nms_threshold)
    return final_boxes

def run_evaluation(img, gt_boxes, pred_boxes, iou_thresh=0.5):
    """
    Returns (tp_list, fp_list, fn_list)
    tp_list: list of (pred_box, gt_box)
    fp_list: list of pred_box
    fn_list: list of gt_box
    """
    matched_gt = set()
    fp_list = []
    tp_list = []
    
    # Sort preds by score descending ideally, but usually SCRFD output is sorted? 
    # NMS usually returns sorted by score.
    # We'll trust order or sort if needed. 
    # Let's sort to be safe since we merged scales.
    pred_boxes.sort(key=lambda x: x[4], reverse=True)

    for pred in pred_boxes:
        best_iou = 0
        best_idx = -1
        # pred is [x1, y1, x2, y2, score]
        pred_coord = pred[:4]
        
        for j, gt in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou = compute_iou(pred_coord, gt)
            if iou > best_iou:
                best_iou = iou
                best_idx = j
        
        if best_iou >= iou_thresh:
            matched_gt.add(best_idx)
            tp_list.append((pred, gt_boxes[best_idx]))
        else:
            fp_list.append(pred)
            
    fn_list = []
    for j, gt in enumerate(gt_boxes):
        if j not in matched_gt:
            fn_list.append(gt)
            
    return tp_list, fp_list, fn_list

def save_error_artifact(out_dir, img, box, box_type, meta, cap_counter):
    if cap_counter[box_type] >= 200:
        return
        
    filename = meta["filename"].replace("/", "_").replace("\\", "_")
    base_name = os.path.splitext(filename)[0]
    
    # Save Image
    # Draw logic is specific:
    # FP: Draw Pred (Red) + matched GT? No, FP means NO matched GT. 
    # But usually helpful to see nearby GT. 
    # Instructions: "FP examples: save annotated image with predicted boxes (red)... and GT boxes (green) if present."
    # FN examples: "GT boxes (green) and show NO MATCHED PREDICTIONS"
    
    # We pass all GTs and all Preds for context in drawing? 
    # The helper `draw_boxes` takes list of preds and list of gts.
    
    # For extraction focus:
    # We might want to crop or just save full image. "save annotated image". Full image is safer for context.
    
    annotated = draw_boxes(img, pred_boxes=meta["all_preds"], gt_boxes=meta["all_gts"])
    
    # Highlight the specific error? 
    # Maybe draw the specific FP box thicker? 
    # For now, standard drawing is enough as per requirements.
    
    img_save_path = os.path.join(out_dir, f"{base_name}_{box_type}_{cap_counter[box_type]}.jpg")
    cv2.imwrite(img_save_path, annotated)
    
    # Save JSON
    json_path = os.path.join(out_dir, f"{base_name}_{box_type}_{cap_counter[box_type]}.json")
    with open(json_path, "w") as f:
        json.dump(meta["info"], f, indent=2)
        
    cap_counter[box_type] += 1

def analyze_config(config_name, config, img_paths, ground_truth):
    print(f"🔬 Analyzing {config_name} config...")
    
    out_dir = os.path.join(OUTPUT_ROOT, config_name)
    fp_dir = os.path.join(out_dir, "fp")
    fn_dir = os.path.join(out_dir, "fn")
    os.makedirs(fp_dir, exist_ok=True)
    os.makedirs(fn_dir, exist_ok=True)
    
    stats = {s: {"fp": 0, "fn": 0} for s in SLICES}
    total_errors = 0
    
    cap_counter = {"fp": 0, "fn": 0}
    
    for i, path in enumerate(img_paths):
        print(f"Processing {i+1}/{len(img_paths)}", end="\r")
        filename = os.path.relpath(path, start=IMG_DIR).replace("\\", "/")
        gt_boxes = ground_truth.get(filename, [])
        if not gt_boxes: continue # Skip empty if no GT? Or treat all preds as FP. Loop continues usually.
        
        img = cv2.imread(path)
        if img is None: continue
        
        # Detect
        # Preprocess?
        # User requirement: "Preprocessing must be applied to the input image BEFORE..." 
        # But both configs use preprocess="none" in this request.
        # Still good to support it.
        if config["preprocess"] != "none":
            p_img = preprocess_image(img, config["preprocess"])
        else:
            p_img = img
            
        pred_boxes = detect_multiscale(p_img, config["scale_mode"], config["threshold"])
        
        # Eval
        tp, fp, fn = run_evaluation(img, gt_boxes, pred_boxes)
        
        # Slice & Save FP
        gt_count = len(gt_boxes)
        
        all_preds_serializable = [ [float(x) for x in p] for p in pred_boxes]
        all_gts_serializable = [ [int(x) for x in g] for g in gt_boxes]
        
        for f in fp:
            slice_label = assign_slice_label(img, f[:4], gt_count=gt_count)
            stats[slice_label]["fp"] += 1
            total_errors += 1
            
            # Save artifact
            meta = {
                "filename": filename,
                "type": "FP",
                "box": [float(x) for x in f],
                "slice": slice_label,
                "all_preds": all_preds_serializable,
                "all_gts": all_gts_serializable,
                "info": {
                    "image_path": path,
                    "config": config,
                    "error_type": "FP",
                    "specific_box": [float(x) for x in f],
                    "slice_label": slice_label
                }
            }
            save_error_artifact(fp_dir, img, f, "fp", meta, cap_counter)
            
        for f in fn:
            slice_label = assign_slice_label(img, f[:4], gt_count=gt_count)
            stats[slice_label]["fn"] += 1
            total_errors += 1
            
            meta = {
                "filename": filename,
                "type": "FN",
                "box": [int(x) for x in f],
                "slice": slice_label,
                "all_preds": all_preds_serializable,
                "all_gts": all_gts_serializable,
                "info": {
                    "image_path": path,
                    "config": config,
                    "error_type": "FN",
                    "specific_box": [int(x) for x in f],
                    "slice_label": slice_label
                }
            }
            save_error_artifact(fn_dir, img, f, "fn", meta, cap_counter)

    print(f"\n✅ {config_name} Analysis Complete. Total Errors: {total_errors}")
    
    # Write Summary CSV
    csv_path = os.path.join(out_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slice", "fp_count", "fn_count", "total_errors", "percent_of_errors"])
        for s in SLICES:
            fp_c = stats[s]["fp"]
            fn_c = stats[s]["fn"]
            tot = fp_c + fn_c
            pct = (tot / total_errors * 100) if total_errors > 0 else 0
            writer.writerow([s, fp_c, fn_c, tot, f"{pct:.2f}%"])
            
    return stats

def main():
    print(f"🚀 Starting SCRFD Error Analysis")
    
    img_paths = sorted(glob(f"{IMG_DIR}/**/*.jpg", recursive=True))
    ground_truth = load_ground_truth(GT_PATH)
    
    # Run Analysis
    stats_baseline = analyze_config("baseline", CONFIGS["baseline"], img_paths, ground_truth)
    stats_best = analyze_config("best", CONFIGS["best"], img_paths, ground_truth)
    
    # Compare
    comp_csv = os.path.join(OUTPUT_ROOT, "comparison.csv")
    comp_data = []
    
    with open(comp_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["slice", "baseline_fp", "baseline_fn", "best_fp", "best_fn", "delta_fp", "delta_fn"])
        
        for s in SLICES:
            b_fp = stats_baseline[s]["fp"]
            b_fn = stats_baseline[s]["fn"]
            best_fp = stats_best[s]["fp"]
            best_fn = stats_best[s]["fn"]
            
            d_fp = best_fp - b_fp
            d_fn = best_fn - b_fn
            
            writer.writerow([s, b_fp, b_fn, best_fp, best_fn, d_fp, d_fn])
            comp_data.append({
                "slice": s,
                "b_fp": b_fp, "b_fn": b_fn,
                "best_fp": best_fp, "best_fn": best_fn,
                "d_fp": d_fp, "d_fn": d_fn,
                "d_total": (best_fp + best_fn) - (b_fp + b_fn)
            })
            
    # Markdown Report
    md_path = os.path.join(OUTPUT_ROOT, "comparison.md")
    
    # Sort for top errors
    baseline_errs = sorted(comp_data, key=lambda x: (x["b_fp"]+x["b_fn"]), reverse=True)
    best_errs = sorted(comp_data, key=lambda x: (x["best_fp"]+x["best_fn"]), reverse=True)
    
    # Biggest improvement (most negative delta FN)
    dataset_improvers = sorted(comp_data, key=lambda x: x["d_fn"])
    top_improv = dataset_improvers[0]
    
    with open(md_path, "w") as f:
        f.write("# SCRFD Error Analysis: Baseline vs Best\n\n")
        f.write("This report compares the Baseline (Single Scale) and Best (Pyramid 0.50) configurations. errors are automatically categorized into heuristic slices to identify weaknesses.\n\n")
        
        f.write("## Top Error Slices (Baseline)\n")
        for x in baseline_errs[:3]:
            f.write(f"- **{x['slice']}**: {x['b_fp']+x['b_fn']} errors (FP={x['b_fp']}, FN={x['b_fn']})\n")
            
        f.write("\n## Top Error Slices (Best)\n")
        for x in best_errs[:3]:
            f.write(f"- **{x['slice']}**: {x['best_fp']+x['best_fn']} errors (FP={x['best_fp']}, FN={x['best_fn']})\n")
            
        f.write(f"\n## Biggest Improvement\n")
        f.write(f"The slice **{top_improv['slice']}** saw the largest reduction in False Negatives ({top_improv['d_fn']}).\n")
        
        f.write("\n## Example Images\n")
        f.write("Check `baseline/fn/` and `best/fn/` for annotated examples.\n")
        # I could list a few files if I tracked them, but generic link is safer
        f.write("- [Baseline FNs](baseline/fn)\n")
        f.write("- [Best FNs](best/fn)\n")

    print(f"\n🏆 Report generated at {md_path}")

if __name__ == "__main__":
    main()
