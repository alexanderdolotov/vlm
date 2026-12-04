"""LoRA fine-tune of Gemma 4 E2B on CarDD crops with Unsloth, and predictions with or without it.

  train    fine-tune on crops from the train split and save the LoRA adapter
  predict  classify crops with the base model, or with --adapter; score.py scores the output

Run on the GPU server with a Python that has Unsloth. Both commands load the same 4-bit weights
the same way, so the base and fine-tuned runs differ only by the adapter.

Gemma 4 E2B keeps a 4.7 GB per-layer embedding table at 16 bits even in its 4-bit weights, too
much for an 8 GB card next to the rest. It stays in system RAM here.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

import tracking
from classify import PROMPTS, add_sample_args, load_rows, parse_label, run

MODEL = "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit"
ADAPTER = "outputs/gemma4-e2b-4bit-lora"
TABLE = "model.language_model.embed_tokens_per_layer"
# Attention and MLP layers of the language and image parts, for the MLX and Ray versions (a name also
# matches a layer's parent). Not "all-linear": that wraps the image input layer, which mlx-vlm reads
# directly.
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
                  "per_layer_input_gate", "per_layer_projection", "per_layer_model_projection"]
# every module on the GPU except that table
DEVICE_MAP = {f"model.language_model.{name}": 0 for name in (
    "embed_tokens", "layers", "norm", "rotary_emb", "per_layer_model_projection", "per_layer_projection_norm")}
DEVICE_MAP.update({"model.vision_tower": 0, "model.embed_vision": 0, "lm_head": 0, TABLE: "cpu"})


def messages(image):
    """The question as classify.py asks it: the image, then the prompt."""
    return [{"role": "user", "content": [{"type": "image", "image": image},
                                         {"type": "text", "text": PROMPTS["plain"]}]}]


def example(image, label):
    """One training example; the loss is computed on the completion only."""
    answer = [{"type": "text", "text": json.dumps({"label": label})}]
    return {"prompt": messages(image), "completion": [{"role": "assistant", "content": answer}]}


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def keep_table_in_ram(model):
    """Replace the per-layer embedding with a lookup that sends only the rows needed to the GPU."""
    import torch

    class TableInRam(torch.nn.Module):
        def __init__(self, table, scale):
            super().__init__()
            self.table, self.scale = table, scale  # a plain attribute, so .to(), LoRA and saving skip it

        def forward(self, input_ids):
            rows = torch.nn.functional.embedding(input_ids.cpu(), self.table)
            return (rows * self.scale).to(input_ids.device)

    parent_name, name = TABLE.rsplit(".", 1)
    parent = model.get_submodule(parent_name)
    old = getattr(parent, name)
    # accelerate leaves an empty "meta" weight on a CPU module and holds the values in its hook
    table = old._hf_hook.weights_map["weight"] if old.weight.is_meta else old.weight
    setattr(parent, name, TableInRam(table.detach().cpu(), old.scalar_embed_scale))


def load_model():
    from unsloth import FastVisionModel  # before transformers, which it patches
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(MODEL)
    config.audio_config = None  # images only: leaves out 0.6 GB of audio layers
    config.quantization_config["llm_int8_enable_fp32_cpu_offload"] = True  # allows the table on the CPU
    model, processor = FastVisionModel.from_pretrained(
        MODEL, config=config, device_map=DEVICE_MAP, use_gradient_checkpointing="unsloth")
    keep_table_in_ram(model)
    model.hf_device_map = {"": 0}  # or the trainer refuses a model that is partly on the CPU
    return model, processor


def add_lora(model):
    from unsloth import FastVisionModel

    return FastVisionModel.get_peft_model(
        model, r=16, lora_alpha=16, target_modules="all-linear", random_state=3407)


def train(args):
    model, processor = load_model()
    import torch
    from trl import SFTConfig, SFTTrainer
    from unsloth.trainer import UnslothVisionDataCollator

    rows = load_rows(args)
    data = [example(load_image(Path(args.crops_dir) / r["file"]), r["label"]) for r in rows]
    print(f"training on {len(data)} crops", flush=True)
    model = add_lora(model)
    settings = {"model": MODEL, "crops": len(data), "per_class": args.per_class, "epochs": args.epochs,
                "learning_rate": args.lr, "seed": args.seed}
    with tracking.run(Path(args.adapter).name, settings, tags={"kind": "train", "backend": "unsloth-cuda"}):
        trainer = SFTTrainer(
            model=model, train_dataset=data, processing_class=processor.tokenizer,
            data_collator=UnslothVisionDataCollator(model, processor), callbacks=[tracking.trainer_callback()],
            args=SFTConfig(
                output_dir=args.adapter, num_train_epochs=args.epochs, learning_rate=args.lr,
                per_device_train_batch_size=1, gradient_accumulation_steps=4, optim="adamw_8bit",
                lr_scheduler_type="cosine", warmup_ratio=0.03, max_grad_norm=0.3, weight_decay=0.001,
                logging_steps=10, save_strategy="no", seed=3407, report_to="none", max_length=2048,
                remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}))
        with tracking.span("train", {"crops": len(data)}):
            result = trainer.train()
        model.save_pretrained(args.adapter)
        summary = {**settings, "minutes": round(result.metrics["train_runtime"] / 60, 1),
                   "peak_gpu_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2)}
        Path(args.adapter, "training.json").write_text(json.dumps(summary, indent=2) + "\n")
        tracking.log_metrics({k: summary[k] for k in ("minutes", "peak_gpu_gb")})
        tracking.log_adapter(args.adapter)
    print(json.dumps(summary, indent=2))


def check_not_stale(out, weights):
    """A run resumes from `out`, so predictions from an earlier adapter would be kept as this one's."""
    if out.exists() and out.stat().st_mtime < weights.stat().st_mtime:
        raise SystemExit(f"{out} is older than the adapter: move it away and run again")


def predict(args):
    name = Path(args.adapter).name if args.adapter else "gemma4-e2b-4bit-base"
    out = Path(args.out or f"outputs/hf__{name}__{args.split}.jsonl")
    weights = Path(args.adapter, "adapter_model.safetensors") if args.adapter else None
    if weights:
        check_not_stale(out, weights)

    model, processor = load_model()
    from unsloth import FastVisionModel

    if weights:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        model = add_lora(model)
        result = set_peft_model_state_dict(model, load_file(weights))
        missing = [k for k in result.missing_keys if "lora_" in k]
        if missing or result.unexpected_keys:
            raise RuntimeError(f"adapter does not match the model: {(missing + list(result.unexpected_keys))[:3]}")
    FastVisionModel.for_inference(model)

    def answer(row):
        image = load_image(Path(args.crops_dir) / row["file"])
        text = processor.apply_chat_template(messages(image), add_generation_prompt=True, tokenize=False)
        inputs = processor(images=image, text=text, add_special_tokens=False, return_tensors="pt").to("cuda")
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        reply = processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_label(reply), reply

    run(load_rows(args), out, answer, info={"model": MODEL, "adapter": args.adapter or "none", "split": args.split})


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train")
    add_sample_args(training)
    training.set_defaults(split="train", per_class=500)
    training.add_argument("--epochs", type=float, default=1)
    training.add_argument("--lr", type=float, default=1e-4)
    training.add_argument("--adapter", default=ADAPTER, help="where to save the LoRA adapter")

    predicting = commands.add_parser("predict")
    add_sample_args(predicting)
    predicting.add_argument("--adapter", help="a saved LoRA adapter; without it the base model answers")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "train" and args.split != "train":
        parser.error("train only on the train split: val and test are for scoring")
    {"train": train, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
