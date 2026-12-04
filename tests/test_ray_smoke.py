"""The whole Ray path on this machine: two CPU workers, a tiny random Gemma 4, plain coloured squares.

Slow and downloads the 60 MB test model, so it runs only when asked:
  RAY_SMOKE=1 .venv-ray/bin/pytest tests/test_ray_smoke.py
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from classify import read_records
from prepare_crops import FIELDS, LABELS

pytestmark = pytest.mark.skipif(not os.environ.get("RAY_SMOKE"), reason="set RAY_SMOKE=1 to run")
SCRIPT = Path(__file__).resolve().parent.parent / "finetune_ray.py"
TINY = "trl-internal-testing/tiny-Gemma4ForConditionalGeneration"


def make_crops(folder):
    rows = []
    for split, count in (("train", 12), ("val", 4)):
        (folder / split).mkdir(parents=True)
        for number in range(count):
            name = f"{split}/{number}.jpg"
            Image.new("RGB", (96, 80), (20 * number % 256, 90, 160)).save(folder / name)
            rows.append(dict(zip(FIELDS, [split, name, LABELS[number % 6], number, number, 10, 10])))
    with open(folder / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_train_then_predict_with_two_workers(tmp_path):
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("ray")
    make_crops(tmp_path / "crops")
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    env = {**os.environ, "MLFLOW_TRACKING_URI": uri}

    def script(*args):
        subprocess.run([sys.executable, str(SCRIPT), *args, "--cpu", "--num-workers", "2", "--crops-dir",
                        str(tmp_path / "crops")], cwd=tmp_path, env=env, check=True, timeout=600)

    script("train", "--model-id", TINY, "--batch-size", "2", "--grad-accum", "1", "--max-steps", "2",
           "--save-steps", "1", "--logging-steps", "1", "--storage-path", "ray", "--adapter", "adapter")
    script("predict", "--adapter", "adapter", "--out", "predictions.jsonl")

    assert (tmp_path / "adapter" / "adapter_model.safetensors").exists()
    assert len(read_records(tmp_path / "predictions.jsonl")) == 4
    client = mlflow.MlflowClient(uri)
    experiment = client.get_experiment_by_name("cardd-damage-type").experiment_id
    runs = {run.data.tags["kind"]: run for run in client.search_runs([experiment])}
    assert set(runs) == {"train", "predict"}
    assert len(client.get_metric_history(runs["train"].info.run_id, "loss")) == 2
