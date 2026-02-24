"""
Split VGGFace2 subset identities into val/test, then create gallery/probe CSVs.

Identity-level split ensures NO identity leakage between val and test.
Gallery: N images per identity (default 3).
Probe:   remaining images per identity.
Identities with fewer than gallery_per_id + 1 images are excluded.

Outputs:
    splits/vgg_val_ids.txt
    splits/vgg_test_ids.txt
    splits/vgg_val_gallery.csv      splits/vgg_val_probe.csv
    splits/vgg_test_gallery.csv     splits/vgg_test_probe.csv
"""

import os
import sys
import csv
import random
import argparse

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

# paths resolved at runtime based on --exp


def load_index(csv_path):
    """Return dict {identity: [image_path, ...]}."""
    id_to_imgs = {}
    with open(csv_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ident = row["identity"]
            img = row["image_path"]
            id_to_imgs.setdefault(ident, []).append(img)
    return id_to_imgs


def write_id_list(path, ids):
    with open(path, "w") as f:
        for ident in sorted(ids):
            f.write(ident + "\n")


def write_gallery_probe(identities, id_to_imgs, prefix, gallery_per_id, rng,
                        splits_dir):
    """Write gallery/probe CSVs for a set of identities. Returns stats."""
    gallery_rows = []
    probe_rows = []

    for ident in sorted(identities):
        imgs = id_to_imgs[ident][:]
        rng.shuffle(imgs)
        gallery = imgs[:gallery_per_id]
        probe = imgs[gallery_per_id:]
        for img in gallery:
            gallery_rows.append((ident, img))
        for img in probe:
            probe_rows.append((ident, img))

    gallery_csv = os.path.join(splits_dir, f"{prefix}_gallery.csv")
    probe_csv = os.path.join(splits_dir, f"{prefix}_probe.csv")

    for path, rows in [(gallery_csv, gallery_rows), (probe_csv, probe_rows)]:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["identity", "image_path"])
            writer.writerows(rows)

    return len(gallery_rows), len(probe_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Split VGGFace2 subset into val/test with gallery/probe."
    )
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--val_ratio", type=float, default=0.8,
                        help="Fraction of identities for validation (default: 0.8)")
    parser.add_argument("--gallery_per_id", type=int, default=3,
                        help="Number of gallery images per identity (default: 3)")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing split files")
    parser.add_argument("--exp", type=str, default=None,
                        help="Experiment folder name (e.g. exp_150ids)")
    args = parser.parse_args()

    # resolve paths based on --exp
    if args.exp:
        index_csv = os.path.join(parent_dir, "data", args.exp,
                                 "vggface2_subset_index.csv")
        splits_dir = os.path.join(parent_dir, "splits", args.exp)
    else:
        index_csv = os.path.join(parent_dir, "data",
                                 "vggface2_subset_index.csv")
        splits_dir = os.path.join(parent_dir, "splits")

    min_images = args.gallery_per_id + 1

    if not os.path.exists(index_csv):
        print(f"error: index file not found: {index_csv}")
        print("run first: python scripts/index_vggface2_subset.py --dataset_root <PATH>")
        sys.exit(1)

    id_to_imgs = load_index(index_csv)
    print(f"loaded {len(id_to_imgs)} identities from index")

    # filter identities with too few images
    eligible = {k: v for k, v in id_to_imgs.items() if len(v) >= min_images}
    excluded = len(id_to_imgs) - len(eligible)
    if excluded:
        print(f"excluded {excluded} identities with < {min_images} images")
    print(f"eligible identities: {len(eligible)}")

    os.makedirs(splits_dir, exist_ok=True)

    val_ids_path = os.path.join(splits_dir, "vgg_val_ids.txt")
    test_ids_path = os.path.join(splits_dir, "vgg_test_ids.txt")

    if not args.force:
        for p in [val_ids_path, test_ids_path]:
            if os.path.exists(p):
                print("split files already exist - use --force to overwrite")
                sys.exit(1)

    rng = random.Random(args.seed)
    all_ids = sorted(eligible.keys())
    rng.shuffle(all_ids)

    val_count = int(len(all_ids) * args.val_ratio)
    val_ids = set(all_ids[:val_count])
    test_ids = set(all_ids[val_count:])

    # verify disjoint
    assert len(val_ids & test_ids) == 0, "identity leakage detected!"

    write_id_list(val_ids_path, val_ids)
    write_id_list(test_ids_path, test_ids)

    print(f"\nvalidation identities : {len(val_ids)}")
    print(f"test identities       : {len(test_ids)}")

    # gallery / probe (separate rng so identity split doesn't affect this)
    rng_gp = random.Random(args.seed + 1)
    vg, vp = write_gallery_probe(val_ids, eligible, "vgg_val", args.gallery_per_id, rng_gp,
                                  splits_dir)
    tg, tp = write_gallery_probe(test_ids, eligible, "vgg_test", args.gallery_per_id, rng_gp,
                                  splits_dir)

    print(f"\nval  gallery: {vg} images   probe: {vp} images")
    print(f"test gallery: {tg} images   probe: {tp} images")
    print(f"\nsaved to {splits_dir}/")


if __name__ == "__main__":
    main()
