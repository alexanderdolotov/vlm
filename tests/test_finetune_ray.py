import json
import os

import pytest

import finetune_ray
from finetune_ray import base_model, collate, copy_adapter, lora_targets, ray_parser


def test_defaults():
    args = ray_parser().parse_args(["train"])
    assert (args.split, args.num_workers, args.cpu, args.adapter) == ("train", 1, False, finetune_ray.ADAPTER)
    assert ray_parser().parse_args(["predict"]).split == "val"


def test_predicting_with_an_adapter_uses_the_model_it_was_trained_on(tmp_path):
    (tmp_path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "some/model"}))
    assert base_model(ray_parser().parse_args(["predict", "--adapter", str(tmp_path)])) == "some/model"
    assert base_model(ray_parser().parse_args(["predict"])) == finetune_ray.MODEL


def test_an_unchanged_adapter_is_not_renewed(tmp_path):
    source, target = tmp_path / "checkpoint", tmp_path / "adapter"
    source.mkdir()
    weights = source / finetune_ray.ADAPTER_WEIGHTS
    weights.write_text("one")
    copy_adapter(source, target)
    os.utime(target / weights.name, (1, 1))
    copy_adapter(source, target)
    assert (target / weights.name).stat().st_mtime == 1
    weights.write_text("two")
    copy_adapter(source, target)
    assert (target / weights.name).read_text() == "two"
    assert (target / weights.name).stat().st_mtime > 1


def test_lora_reaches_wrapped_layers_and_leaves_audio_out():
    torch = pytest.importorskip("torch")
    wrapped = torch.nn.ModuleDict({"linear": torch.nn.Linear(2, 2)})
    model = torch.nn.ModuleDict({
        "vision": torch.nn.ModuleDict({"q_proj": wrapped}),
        "language": torch.nn.ModuleDict({"q_proj": torch.nn.Linear(2, 2), "other": torch.nn.Linear(2, 2)}),
        "audio": torch.nn.ModuleDict({"q_proj": torch.nn.Linear(2, 2)})})
    assert lora_targets(model, ["q_proj"]) == ["vision.q_proj.linear", "language.q_proj"]
    with pytest.raises(ValueError):
        lora_targets(model, ["qkv"])


class LetterProcessor:
    """A stand-in processor: one token per character, padded with zeros."""

    def __init__(self, side):
        self.side = side

    def apply_chat_template(self, messages, add_generation_prompt=False, tokenize=False):
        question = messages[0]["content"][1]["text"][:5] + ">"
        return question if add_generation_prompt else question + messages[1]["content"][0]["text"]

    def tokenizer(self, text, add_special_tokens=False):
        return {"input_ids": [ord(letter) for letter in text]}

    def __call__(self, images, text, **options):
        import torch

        ids = [self.tokenizer(t)["input_ids"] for t in text]
        width = max(map(len, ids))

        def pad(row):
            blank = [0] * (width - len(row))
            return blank + row if self.side == "left" else row + blank

        return {"input_ids": torch.tensor([pad(row) for row in ids]),
                "attention_mask": torch.tensor([pad([1] * len(row)) for row in ids])}


@pytest.mark.parametrize("side", ["left", "right"])
def test_only_the_answer_is_learned(side):
    pytest.importorskip("torch")
    from finetune_gemma import example

    batch = collate(LetterProcessor(side), [example("image", "dent"), example("image", "glass shatter")])
    learned = ["".join(chr(t) for t in row.tolist() if t != -100) for row in batch["labels"]]
    assert learned == ['{"label": "dent"}', '{"label": "glass shatter"}']
