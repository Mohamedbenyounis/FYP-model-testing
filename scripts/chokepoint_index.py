#!/usr/bin/env python
"""
PART 1 — Build a frame-level index from ChokePoint groundtruth XMLs.

Reads the extracted groundtruth XMLs and full-frame directories to produce
a CSV with one row per (frame, person) annotation.

Usage:
    python scripts/chokepoint_index.py \
        --data_root data/chokepoint/raw \
        --out data/chokepoint/index.csv

Output columns:
    sequence_id, camera_id, frame_path, frame_number, subject_id,
    left_eye_x, left_eye_y, right_eye_x, right_eye_y, crop_path
"""

import os
import sys
import csv
import argparse
import xml.etree.ElementTree as ET
import glob

script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)


def parse_sequence_name(xml_name):
    """Parse 'P1E_S1_C1' from filename like P1E_S1_C1.xml."""
    base = xml_name.replace(".xml", "")
    parts = base.split("_")
    # e.g. P1E_S1_C1 or P2E_S1_C1.1
    portal = parts[0]           # P1E
    session = parts[1]          # S1
    camera = "_".join(parts[2:])  # C1 or C1.1
    seq_id = f"{portal}_{session}_{camera}"
    return seq_id, portal, session, camera


def parse_groundtruth_xml(xml_path):
    """Parse a ChokePoint groundtruth XML, yield (frame_number, person_id, lx, ly, rx, ry)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    for frame_el in root.findall("frame"):
        frame_num = frame_el.get("number")
        for person_el in frame_el.findall("person"):
            pid = person_el.get("id")
            le = person_el.find("leftEye")
            re = person_el.find("rightEye")
            lx = int(le.get("x")) if le is not None else ""
            ly = int(le.get("y")) if le is not None else ""
            rx = int(re.get("x")) if re is not None else ""
            ry = int(re.get("y")) if re is not None else ""
            yield frame_num, pid, lx, ly, rx, ry


def find_frame_path(raw_dir, seq_id, frame_number):
    """Find the full-frame JPG for a given sequence and frame number."""
    frame_dir = os.path.join(raw_dir, seq_id)
    if os.path.isdir(frame_dir):
        jpg = os.path.join(frame_dir, f"{frame_number}.jpg")
        if os.path.exists(jpg):
            return jpg
    return ""


def find_crop_path(raw_dir, seq_id, person_id, frame_number):
    """Find the pre-cropped face PGM."""
    crop_dir = os.path.join(raw_dir, seq_id, person_id)
    if os.path.isdir(crop_dir):
        pgm = os.path.join(crop_dir, f"{frame_number}.pgm")
        if os.path.exists(pgm):
            return pgm
    return ""


def main():
    ap = argparse.ArgumentParser(
        description="Build frame-level index from ChokePoint groundtruth.")
    ap.add_argument("--data_root", default="data/chokepoint/raw",
                    help="Extracted raw directory")
    ap.add_argument("--out", default="data/chokepoint/index.csv",
                    help="Output CSV path")
    ap.add_argument("--sequences", nargs="*", default=None,
                    help="Filter to specific sequence prefixes (e.g. P1E)")
    args = ap.parse_args()

    raw_dir = (args.data_root if os.path.isabs(args.data_root)
               else os.path.join(project_dir, args.data_root))
    out_path = (args.out if os.path.isabs(args.out)
                else os.path.join(project_dir, args.out))

    gt_dir = os.path.join(raw_dir, "groundtruth")
    if not os.path.isdir(gt_dir):
        print(f"ERROR: groundtruth dir not found: {gt_dir}")
        sys.exit(1)

    xml_files = sorted(glob.glob(os.path.join(gt_dir, "*.xml")))
    print(f"Found {len(xml_files)} groundtruth XML files")

    rows = []
    seq_filter = args.sequences  # e.g. ["P1E"]

    for xml_path in xml_files:
        xml_name = os.path.basename(xml_path)
        seq_id, portal, session, camera = parse_sequence_name(xml_name)

        # Filter if requested
        if seq_filter:
            if not any(seq_id.startswith(pf) for pf in seq_filter):
                continue

        # Only process sequences where we have full frames
        frame_dir = os.path.join(raw_dir, seq_id)
        has_frames = os.path.isdir(frame_dir) and any(
            f.endswith(".jpg") for f in os.listdir(frame_dir))

        if not has_frames:
            print(f"  SKIP {seq_id} (no full-frame JPGs found)")
            continue

        n_anno = 0
        for frame_num, pid, lx, ly, rx, ry in parse_groundtruth_xml(xml_path):
            frame_path = find_frame_path(raw_dir, seq_id, frame_num)
            crop_path = find_crop_path(raw_dir, seq_id, pid, frame_num)

            rows.append({
                "sequence_id": seq_id,
                "camera_id": camera,
                "frame_path": frame_path,
                "frame_number": frame_num,
                "subject_id": pid,
                "left_eye_x": lx,
                "left_eye_y": ly,
                "right_eye_x": rx,
                "right_eye_y": ry,
                "crop_path": crop_path,
                "split_tag": "",
            })
            n_anno += 1

        print(f"  {seq_id}: {n_anno} face annotations"
              + (" (frames found)" if has_frames else ""))

    # Also add empty-annotation frames (no face) for representative negative samples
    # We skip this for now — pipeline will handle det_miss naturally

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fieldnames = [
        "sequence_id", "camera_id", "frame_path", "frame_number",
        "subject_id", "left_eye_x", "left_eye_y", "right_eye_x",
        "right_eye_y", "crop_path", "split_tag"
    ]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    unique_ids = set(r["subject_id"] for r in rows)
    unique_seqs = set(r["sequence_id"] for r in rows)
    n_with_frame = sum(1 for r in rows if r["frame_path"])
    n_with_crop = sum(1 for r in rows if r["crop_path"])

    print(f"\n=== Index Summary ===")
    print(f"Total annotations:  {len(rows)}")
    print(f"Unique sequences:   {len(unique_seqs)}")
    print(f"Unique subjects:    {len(unique_ids)}  {sorted(unique_ids)}")
    print(f"With full-frame:    {n_with_frame}")
    print(f"With crop:          {n_with_crop}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
