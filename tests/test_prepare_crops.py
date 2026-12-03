import csv
import json

from PIL import Image

from prepare_crops import SPLITS, crop_window, prepare


def test_window_pads_the_box():
    assert crop_window([100, 100, 200, 100], (1000, 800), pad=0.1, min_side=0) == (80, 90, 320, 210)


def test_window_is_shifted_not_shrunk_at_an_edge():
    assert crop_window([0, 0, 10, 10], (1000, 800), min_side=64) == (0, 0, 64, 64)
    assert crop_window([990, 790, 10, 10], (1000, 800), min_side=64) == (936, 736, 1000, 800)


def test_window_never_exceeds_the_image():
    assert crop_window([0, 0, 1000, 800], (1000, 800)) == (0, 0, 1000, 800)


def test_prepare_writes_one_crop_per_annotation(tmp_path):
    coco, out = tmp_path / "coco", tmp_path / "out"
    (coco / "annotations").mkdir(parents=True)
    for split in SPLITS:
        (coco / f"{split}2017").mkdir()
        Image.new("RGB", (200, 100), "gray").save(coco / f"{split}2017" / "a.jpg")
        (coco / "annotations" / f"instances_{split}2017.json").write_text(json.dumps({
            "categories": [{"id": 1, "name": "dent"}, {"id": 2, "name": "scratch"}],
            "images": [{"id": 7, "file_name": "a.jpg", "width": 200, "height": 100}],
            "annotations": [
                {"id": 1, "image_id": 7, "category_id": 1, "bbox": [10, 10, 80, 70]},
                {"id": 2, "image_id": 7, "category_id": 2, "bbox": [100, 20, 90, 70]}]}))

    rows = prepare(coco, out)

    assert [r["label"] for r in rows] == ["dent", "scratch"] * 3
    assert all((out / r["file"]).exists() for r in rows)
    with open(out / "manifest.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == 6
