"""
Index a limited subset of VGGFace2 for recognition evaluation.

Creates:  data/vggface2_subset_index.csv
Columns:  identity, image_path
"""

import os
import sys
import csv
import random
import argparse
from glob import glob

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

DEFAULT_MAX_IDS = 50
DEFAULT_MAX_IMGS = 15
DEFAULT_SEED = 42


def discover_identities(dataset_root):
    """Return dict {identity_folder_name: [image_paths]}."""
    identities = {}
    for entry in sorted(os.listdir(dataset_root)):
        id_dir = os.path.join(dataset_root, entry)
        if not os.path.isdir(id_dir):
            continue
        imgs = sorted(
            glob(os.path.join(id_dir, "*.jpg"))
            + glob(os.path.join(id_dir, "*.png"))
            + glob(os.path.join(id_dir, "*.jpeg"))
        )
        if imgs:
            identities[entry] = imgs
    return identities


def main():
    parser = argparse.ArgumentParser(
        description="Index a limited VGGFace2 subset for recognition evaluation."
    )
    parser.add_argument(
        "--dataset_root", type=str, required=True,
        help="Root directory of VGGFace2 (contains identity folders)"
    )
    parser.add_argument("--max_ids", type=int, default=DEFAULT_MAX_IDS,
                        help=f"Max identities to select (default: {DEFAULT_MAX_IDS})")
    parser.add_argument("--max_imgs_per_id", type=int, default=DEFAULT_MAX_IMGS,
                        help=f"Max images per identity (default: {DEFAULT_MAX_IMGS})")
    parser.add_argument("--min_imgs_per_id", type=int, default=4,
                        help="Min images an identity must have to be eligible (default: 4)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed (default: {DEFAULT_SEED})")
    parser.add_argument("--exp", type=str, default=None,
                        help="Experiment folder name (e.g. exp_150ids). "
                             "Outputs go to data/<exp>/")
    args = parser.parse_args()

    # resolve output path
    if args.exp:
        output_csv = os.path.join(parent_dir, "data", args.exp,
                                  "vggface2_subset_index.csv")
    else:
        output_csv = os.path.join(parent_dir, "data",
                                  "vggface2_subset_index.csv")

    print(f"scanning dataset root: {args.dataset_root}")
    identities = discover_identities(args.dataset_root)
    print(f"found {len(identities)} identities total on disk")

    # filter identities that have enough images
    eligible = {k: v for k, v in identities.items() if len(v) >= args.min_imgs_per_id}
    print(f"identities with >= {args.min_imgs_per_id} images: {len(eligible)}")

    rng = random.Random(args.seed)

    # select identities from eligible pool
    all_ids = sorted(eligible.keys())
    rng.shuffle(all_ids)
    selected_ids = sorted(all_ids[: args.max_ids])
    print(f"selected {len(selected_ids)} identities (seed={args.seed})")

    # select images per identity
    rows = []
    for ident in selected_ids:
        imgs = eligible[ident][:]
        rng.shuffle(imgs)
        chosen = sorted(imgs[: args.max_imgs_per_id])
        for img_path in chosen:
            rows.append((ident, img_path))

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    with open(output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["identity", "image_path"])
        writer.writerows(rows)

    # stats
    num_ids = len(selected_ids)
    total_imgs = len(rows)
    avg_imgs = total_imgs / num_ids if num_ids else 0

    print(f"\nnum_identities_selected : {num_ids}")
    print(f"total_images_selected   : {total_imgs}")
    print(f"avg_images_per_identity : {avg_imgs:.1f}")
    print(f"saved to: {output_csv}")


if __name__ == "__main__":
    main()
