"""Cut one crop per annotated damage out of CarDD, keeping the published splits.

Writes data/crops/<split>/<annotation_id>.jpg and data/crops/manifest.csv.
"""
import argparse
import csv
import json
from pathlib import Path

from PIL import Image

LABELS = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]
SPLITS = ["train", "val", "test"]
FIELDS = ["split", "file", "label", "image_id", "annotation_id", "box_w", "box_h"]


def crop_window(bbox, image_size, pad=0.15, min_side=64):
    """COCO box [x, y, w, h] -> (left, top, right, bottom) with context around it.

    The window is padded by `pad` of the box size on every side, is at least `min_side`
    pixels each way, and stays inside the image (shifted rather than shrunk at an edge).
    """
    x, y, w, h = bbox

    def span(start, length, limit):
        size = min(max(length * (1 + 2 * pad), min_side), limit)
        low = start + length / 2 - size / 2
        low = min(max(low, 0), limit - size)
        return round(low), round(low + size)

    left, right = span(x, w, image_size[0])
    top, bottom = span(y, h, image_size[1])
    return left, top, right, bottom


def prepare(coco_dir, out_dir, pad=0.15, min_side=64):
    """Write the crops and the manifest; return the manifest rows."""
    coco_dir, out_dir = Path(coco_dir), Path(out_dir)
    rows = []
    for split in SPLITS:
        data = json.loads((coco_dir / "annotations" / f"instances_{split}2017.json").read_text())
        names = {c["id"]: c["name"] for c in data["categories"]}
        unknown = set(names.values()) - set(LABELS)
        if unknown:
            raise ValueError(f"unexpected categories in {split}: {sorted(unknown)}")
        images = {i["id"]: i for i in data["images"]}
        by_image = {}
        for ann in data["annotations"]:
            by_image.setdefault(ann["image_id"], []).append(ann)
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        for image_id, anns in sorted(by_image.items()):
            info = images[image_id]
            with Image.open(coco_dir / f"{split}2017" / info["file_name"]) as source:
                if source.size != (info["width"], info["height"]):
                    raise ValueError(f"{info['file_name']}: size {source.size} differs from the annotations")
                image = source.convert("RGB")
            for ann in anns:
                name = f"{split}/{ann['id']}.jpg"
                image.crop(crop_window(ann["bbox"], image.size, pad, min_side)).save(out_dir / name, quality=95)
                rows.append({
                    "split": split, "file": name, "label": names[ann["category_id"]],
                    "image_id": image_id, "annotation_id": ann["id"],
                    "box_w": round(ann["bbox"][2]), "box_h": round(ann["bbox"][3]),
                })
    with open(out_dir / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco-dir", default="CarDD_release/CarDD_COCO")
    parser.add_argument("--out-dir", default="data/crops")
    parser.add_argument("--pad", type=float, default=0.15, help="context around the box, as a share of its size")
    parser.add_argument("--min-side", type=int, default=64)
    args = parser.parse_args()
    rows = prepare(args.coco_dir, args.out_dir, args.pad, args.min_side)
    for split in SPLITS:
        print(f"{split}: {sum(r['split'] == split for r in rows)} crops")
    print(f"manifest: {Path(args.out_dir) / 'manifest.csv'}")


if __name__ == "__main__":
    main()
