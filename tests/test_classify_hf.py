import json

from classify import run
from classify_hf import DESCRIPTIONS, TEXTS, best_label
from prepare_crops import LABELS


def test_every_label_has_a_description():
    assert list(DESCRIPTIONS) == LABELS
    assert len(TEXTS) == len(LABELS)


def test_best_label_takes_the_highest_score():
    assert best_label([-3.0, -1.0, -2.0, -9.0, -9.0, -9.0]) == "scratch"


def test_run_writes_records_and_resumes(tmp_path):
    rows = [{"file": f"val/{i}.jpg", "image_id": str(i), "label": "dent"} for i in range(3)]
    out, asked = tmp_path / "out.jsonl", []

    def predict(row):
        asked.append(row["file"])
        return "dent", "raw"

    run(rows[:2], out, predict)
    run(rows, out, predict)

    assert asked == ["val/0.jpg", "val/1.jpg", "val/2.jpg"]
    assert [json.loads(line)["pred"] for line in out.read_text().splitlines()] == ["dent"] * 3
