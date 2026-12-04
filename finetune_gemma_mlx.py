"""LoRA fine-tune of Gemma 4 E2B on CarDD crops with Unsloth on an Apple Silicon Mac (MLX).

  train    fine-tune on crops from the train split and save the LoRA adapter
  predict  classify crops with the base model, or with --adapter; score.py scores the output

Same crops, question and output format as finetune_gemma.py, which is the NVIDIA version. Needs
a venv with Unsloth (it brings MLX on a Mac). Training rests after each epoch until the Mac has
cooled; start long runs through thermal_guard.py as well.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent / ".hf-cache"))

import tracking  # noqa: E402
from classify import load_rows, parse_label, run  # noqa: E402
from finetune_gemma import (TARGET_MODULES, build_parser, check_not_stale, example, load_image,  # noqa: E402
                            messages)
from thermal_guard import cool_down, describe  # noqa: E402

MODEL = "unsloth/gemma-4-E2B-it-UD-MLX-4bit"
ADAPTER = "outputs/gemma4-e2b-mlx-lora"


def train(args):
    from unsloth import FastVisionModel, UnslothVisionDataCollator
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    class CoolDownAfterEpoch(TrainerCallback):
        def on_epoch_end(self, training_args, state, control, **kwargs):
            print(f"[cool-down] epoch {state.epoch:g} done, resting", flush=True)
            waited, reading = cool_down(args.cool_minutes * 60, args.cool_to)
            print(f"[cool-down] rested {waited / 60:.1f} min: {describe(reading)}", flush=True)

    model, processor = FastVisionModel.from_pretrained(MODEL)
    model = FastVisionModel.get_peft_model(
        model, r=16, lora_alpha=16, target_modules=TARGET_MODULES, random_state=3407,
        finetune_vision_layers=True, finetune_language_layers=True)

    rows = load_rows(args)
    data = [example(load_image(Path(args.crops_dir) / r["file"]), r["label"]) for r in rows]
    print(f"training on {len(data)} crops", flush=True)
    summary = {"model": MODEL, "crops": len(data), "per_class": args.per_class, "epochs": args.epochs,
               "learning_rate": args.lr, "seed": args.seed}
    with tracking.run(Path(args.adapter).name, summary, tags={"kind": "train", "backend": "mlx"}):
        trainer = SFTTrainer(
            model=model, train_dataset=data, processing_class=processor.tokenizer,
            callbacks=[CoolDownAfterEpoch(), tracking.trainer_callback()],
            data_collator=UnslothVisionDataCollator(model, processor),
            args=SFTConfig(
                output_dir=args.adapter, num_train_epochs=args.epochs, learning_rate=args.lr,
                per_device_train_batch_size=1, gradient_accumulation_steps=4, optim="adamw_8bit",
                lr_scheduler_type="cosine", warmup_ratio=0.03, max_grad_norm=0.3, weight_decay=0.001,
                logging_steps=args.logging_steps, save_strategy="steps", save_steps=args.save_steps,
                save_total_limit=2, seed=3407, report_to="none", max_length=2048,
                remove_unused_columns=False, dataset_text_field="", dataset_kwargs={"skip_prepare_dataset": True}))
        with tracking.span("train", {"crops": len(data)}):
            result = trainer.train()
        model.save_lora_adapters(args.adapter)  # save_pretrained would write the whole merged model

        metrics = getattr(result, "metrics", None) or {}
        if "train_runtime" in metrics:
            summary["minutes"] = round(metrics["train_runtime"] / 60, 1)
            tracking.log_metrics({"minutes": summary["minutes"]})
        Path(args.adapter, "training.json").write_text(json.dumps(summary, indent=2) + "\n")
        tracking.log_adapter(args.adapter)
    print(json.dumps(summary, indent=2))


def predict(args):
    name = Path(args.adapter).name if args.adapter else "gemma4-e2b-mlx-base"
    out = Path(args.out or f"outputs/hf__{name}__{args.split}.jsonl")
    if args.adapter:
        check_not_stale(out, Path(args.adapter, "adapters.safetensors"))

    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(args.adapter or MODEL)
    FastVisionModel.for_inference(model)

    def answer(row):
        image = load_image(Path(args.crops_dir) / row["file"])
        text = processor.apply_chat_template(messages(image), add_generation_prompt=True, tokenize=False)
        inputs = processor(images=image, text=text, add_special_tokens=False, return_tensors="pt")
        output = model.generate(**inputs, max_new_tokens=20, do_sample=False)
        reply = processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return parse_label(reply), reply

    run(load_rows(args), out, answer, info={"model": MODEL, "adapter": args.adapter or "none", "split": args.split})


def main():
    parser = build_parser()
    parser.description = __doc__
    commands = parser._subparsers._group_actions[0].choices
    commands["train"].set_defaults(adapter=ADAPTER)
    commands["train"].add_argument("--logging-steps", type=int, default=10)
    commands["train"].add_argument("--save-steps", type=int, default=100, help="steps between checkpoints")
    commands["train"].add_argument("--cool-minutes", type=float, default=2, help="shortest rest after each epoch")
    commands["train"].add_argument("--cool-to", type=float, default=65, help="rest until CPU and GPU are down to this (C)")
    args = parser.parse_args()
    if args.command == "train" and args.split != "train":
        parser.error("train only on the train split: val and test are for scoring")
    {"train": train, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
