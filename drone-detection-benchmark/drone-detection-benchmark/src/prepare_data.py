"""prepare_data.py — locate the Kaggle YOLO Drone Detection Dataset, write a
Ultralytics-compatible data.yaml, and compute the dataset statistics requested by
Reviewer A (Comment A6): image-resolution range, annotation counts, and the
drone-size distribution (small / medium / large by COCO area rule).

The dataset folder layout is auto-detected, so this works regardless of whether
the export uses train/valid, train/val, or train/test naming.

Usage:
    python src/prepare_data.py --root ./dataset \
        --out data/data.yaml --stats-out results/dataset_stats.json
On Kaggle:
    python src/prepare_data.py --root /kaggle/input/yolo-drone-detection-dataset \
        --out data/data.yaml --stats-out results/dataset_stats.json
"""
import argparse
import json
import os
from glob import glob

import yaml

try:
    from PIL import Image
except ImportError:  # Pillow is always present with ultralytics
    Image = None

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
SPLIT_ALIASES = {
    "train": ["train", "training"],
    "val": ["val", "valid", "validation", "test"],  # this dataset's holdout
}


def find_image_dirs(root):
    """Return {split: images_dir} by scanning for folders that contain images
    and a sibling labels folder."""
    found = {}
    for dirpath, _dirnames, filenames in os.walk(root):
        if os.path.basename(dirpath).lower() != "images":
            continue
        has_img = any(f.lower().endswith(IMG_EXT) for f in filenames)
        if not has_img:
            continue
        parent = os.path.basename(os.path.dirname(dirpath)).lower()
        for split, aliases in SPLIT_ALIASES.items():
            if parent in aliases or any(a in parent for a in aliases):
                # keep the larger directory if a split was already found
                if split not in found or len(filenames) > found[split][1]:
                    found[split] = (dirpath, len(filenames))
                break
    return {k: v[0] for k, v in found.items()}


def label_path_for(img_path):
    d = os.path.dirname(img_path).replace(os.sep + "images", os.sep + "labels")
    base = os.path.splitext(os.path.basename(img_path))[0] + ".txt"
    return os.path.join(d, base)


def split_stats(images_dir):
    imgs = [p for ext in IMG_EXT for p in glob(os.path.join(images_dir, f"*{ext}"))]
    n_images = len(imgs)
    n_instances = 0
    widths, heights = [], []
    small = medium = large = 0  # COCO area rule on absolute pixels
    empty = 0
    for ip in imgs:
        if Image is not None:
            try:
                with Image.open(ip) as im:
                    W, H = im.size
            except Exception:
                continue
        else:
            W = H = None
        if W:
            widths.append(W)
            heights.append(H)
        lp = label_path_for(ip)
        if not os.path.exists(lp) or os.path.getsize(lp) == 0:
            empty += 1
            continue
        with open(lp) as fh:
            lines = [ln.split() for ln in fh if ln.strip()]
        n_instances += len(lines)
        if W:
            for parts in lines:
                # YOLO: class cx cy w h (normalized)
                _, _, _, w, h = (float(x) for x in parts[:5])
                area = (w * W) * (h * H)
                if area < 32 * 32:
                    small += 1
                elif area < 96 * 96:
                    medium += 1
                else:
                    large += 1
    res = {
        "images": n_images,
        "instances": n_instances,
        "images_without_drone": empty,
        "resolution_min": [min(widths), min(heights)] if widths else None,
        "resolution_max": [max(widths), max(heights)] if widths else None,
        "size_distribution": {"small": small, "medium": medium, "large": large},
    }
    tot = small + medium + large
    if tot:
        res["size_distribution_pct"] = {
            "small": round(100 * small / tot, 1),
            "medium": round(100 * medium / tot, 1),
            "large": round(100 * large / tot, 1),
        }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dataset root directory")
    ap.add_argument("--out", default="data/data.yaml")
    ap.add_argument("--stats-out", default="results/dataset_stats.json")
    args = ap.parse_args()

    dirs = find_image_dirs(args.root)
    if "train" not in dirs or "val" not in dirs:
        raise SystemExit(
            f"Could not auto-detect train/val image folders under {args.root}. "
            f"Found: {dirs}. Pass a root that contains */images and */labels."
        )

    data_yaml = {
        "path": os.path.abspath(args.root),
        "train": os.path.relpath(dirs["train"], args.root),
        "val": os.path.relpath(dirs["val"], args.root),
        "nc": 1,
        "names": ["drone"],
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        yaml.safe_dump(data_yaml, fh, sort_keys=False)

    stats = {split: split_stats(d) for split, d in dirs.items()}
    os.makedirs(os.path.dirname(args.stats_out), exist_ok=True)
    with open(args.stats_out, "w") as fh:
        json.dump(stats, fh, indent=2)

    print(f"Wrote {args.out}")
    print(json.dumps(stats, indent=2))
    v = stats.get("val", {})
    if v.get("resolution_min"):
        print("\n--- MANUSCRIPT VALUES (Comment A6) ---")
        print(f"Resolution range: {v['resolution_min'][0]}x{v['resolution_min'][1]} "
              f"to {v['resolution_max'][0]}x{v['resolution_max'][1]} px")
        if "size_distribution_pct" in v:
            sd = v["size_distribution_pct"]
            print(f"Validation drone-size distribution: "
                  f"{sd['small']}% small, {sd['medium']}% medium, {sd['large']}% large")
        print(f"Train/val images: {stats['train']['images']}/{v['images']}; "
              f"instances: {stats['train']['instances']}/{v['instances']}")


if __name__ == "__main__":
    main()
