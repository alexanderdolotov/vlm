import os

import pytest

from classify import parse_label
from finetune_gemma import DEVICE_MAP, TABLE, build_parser, check_not_stale, example


def test_example_asks_with_the_image_first_and_answers_with_the_label():
    item = example("the image", "tire flat")
    assert [part["type"] for part in item["prompt"][0]["content"]] == ["image", "text"]
    assert parse_label(item["completion"][0]["content"][0]["text"]) == "tire flat"


def test_only_the_per_layer_table_stays_on_the_cpu():
    assert [name for name, device in DEVICE_MAP.items() if device == "cpu"] == [TABLE]


def test_training_defaults_to_the_train_split_and_predicting_to_val():
    parser = build_parser()
    assert parser.parse_args(["train"]).split == "train"
    assert parser.parse_args(["predict"]).split == "val"


def test_predictions_older_than_the_adapter_are_refused(tmp_path):
    out, weights = tmp_path / "out.jsonl", tmp_path / "adapter_model.safetensors"
    check_not_stale(out, weights)  # nothing to resume from
    weights.write_text("w")
    out.write_text("p")
    os.utime(out, (1, 1))
    with pytest.raises(SystemExit):
        check_not_stale(out, weights)
