"""LoRA fine-tune of a vision model with Ray, on one machine or a cluster, and predictions with it.

  train    fine-tune on the train split with Ray Train: one process per GPU, on as many machines as the
           Ray cluster has; a failed run continues from its last checkpoint
  predict  classify crops with several copies of the model at once; score.py scores the output

The same crops, question and output format as the other fine-tune scripts, and LoRA on the same kind of
layers. Needs requirements-ray.txt. Set MLFLOW_TRACKING_URI to record the run (see tracking.py).

Each GPU holds a whole copy of the model: more of them train faster, but do not make room for a model
that does not fit on one.
"""
import contextlib
import filecmp
import json
import os
import shutil
import socket
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(HERE / ".hf-cache"))

import tracking  # noqa: E402
from classify import load_rows, parse_label, slugify, write  # noqa: E402
from finetune_gemma import (TARGET_MODULES, build_parser, check_not_stale, example, load_image,  # noqa: E402
                            messages)

MODEL = "google/gemma-4-E2B-it"
ADAPTER = "outputs/ray-lora"
ADAPTER_WEIGHTS = "adapter_model.safetensors"


# ---- model and data -------------------------------------------------------------------------------

def load_model(model_id, four_bit, device):
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(model_id)
    if getattr(config, "audio_config", None) is not None:
        config.audio_config = None  # images only
    options = {"config": config, "dtype": torch.float32 if device.type == "cpu" else torch.bfloat16}
    if four_bit:
        options["quantization_config"] = transformers.BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        options["device_map"] = {"": device}
    return transformers.AutoModelForImageTextToText.from_pretrained(model_id, **options)


def lora_targets(model, names=TARGET_MODULES):
    """The full names of the linear layers to train: those `names` gives as the layer or its parent.

    transformers wraps Gemma 4's image-side layers in a module of that name, so the short names alone,
    which work with MLX, would pick the wrapper. Audio layers are left out: the input is images.
    """
    import torch

    found = [name for name, module in model.named_modules()
             if isinstance(module, torch.nn.Linear) and "audio" not in name and set(name.split(".")[-2:]) & set(names)]
    if not found:
        raise ValueError(f"no linear layer is named any of {names}: give this model's with --target-modules")
    return found


class Crops:
    """Training examples that open each image when it is needed."""

    def __init__(self, rows, crops_dir):
        self.rows, self.crops_dir = rows, Path(crops_dir)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return example(load_image(self.crops_dir / row["file"]), row["label"])


def collate(processor, examples):
    """A padded batch whose labels cover the answers only: the question is not something to learn."""
    import torch

    images = [[item["prompt"][0]["content"][0]["image"]] for item in examples]
    prompts = [processor.apply_chat_template(item["prompt"], add_generation_prompt=True, tokenize=False)
               for item in examples]
    texts = [processor.apply_chat_template(item["prompt"] + item["completion"], tokenize=False) for item in examples]
    batch = processor(images=images, text=texts, add_special_tokens=False, padding=True, return_tensors="pt")

    labels = torch.full_like(batch["input_ids"], -100)
    for row, (prompt, text) in enumerate(zip(prompts, texts)):
        if not text.startswith(prompt):
            raise ValueError("this model's chat template changes the question once it is answered")
        answer = processor.tokenizer(text[len(prompt):], add_special_tokens=False)["input_ids"]
        end = int(batch["attention_mask"][row].nonzero()[-1]) + 1  # the padding may be on either side
        if batch["input_ids"][row, end - len(answer):end].tolist() != answer:
            raise ValueError("the answer's tokens are not at the end of the example")
        labels[row, end - len(answer):end] = batch["input_ids"][row, end - len(answer):end]
    batch["labels"] = labels
    return batch


# ---- Ray ------------------------------------------------------------------------------------------

def start_ray():
    """Join the cluster named by RAY_ADDRESS, or start one on this machine."""
    import ray

    # workers import this folder's modules and record to the same place; no data is shipped to them
    path = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")]))
    ray.init(ignore_reinit_error=True, runtime_env={"env_vars": {
        **tracking.worker_env(), "PYTHONPATH": path, "HF_HOME": os.environ["HF_HOME"]}})


def train_loop(settings):
    """What each Ray Train worker runs; Ray has set up the process group."""
    import ray.train
    import ray.train.torch
    import transformers
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from ray.train import Checkpoint
    from ray.train.huggingface.transformers import RayTrainReportCallback, prepare_trainer

    context = ray.train.get_context()
    first = context.get_world_rank() == 0
    run_id = settings["run_id"]
    tracking.connect()

    def step(name):
        """A trace span for one phase, written by the first worker."""
        if not first:
            return contextlib.nullcontext()
        return tracking.span(name, attributes={"workers": context.get_world_size()}, run_id=run_id)

    previous = ray.train.get_checkpoint()
    with previous.as_directory() if previous else contextlib.nullcontext() as directory:
        if previous and Path(directory, "adapter").is_dir():
            if first:
                print("this run had finished: returning its adapter (a new --run-name trains again)", flush=True)
            ray.train.report({}, checkpoint=Checkpoint.from_directory(directory) if first else None)
            return

        cpu = settings["cpu"]
        with step("load_model"):
            processor = transformers.AutoProcessor.from_pretrained(settings["model_id"])
            device = ray.train.torch.get_device()
            model = load_model(settings["model_id"], settings["load_in_4bit"], device)
            if settings["load_in_4bit"]:
                model = prepare_model_for_kbit_training(model)
            targets = lora_targets(model, settings["target_modules"])
            transformers.set_seed(settings["seed"])  # before the adapter's random starting weights
            model = get_peft_model(model, LoraConfig(
                r=settings["rank"], lora_alpha=settings["rank"], target_modules=targets))
        if first:
            print(f"LoRA on {len(targets)} layers, "
                  f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable parameters", flush=True)

        arguments = transformers.TrainingArguments(
            output_dir=tempfile.mkdtemp(prefix="finetune-"), num_train_epochs=settings["epochs"],
            max_steps=settings["max_steps"], learning_rate=settings["lr"], seed=settings["seed"],
            per_device_train_batch_size=settings["batch_size"], gradient_accumulation_steps=settings["grad_accum"],
            lr_scheduler_type="cosine", warmup_steps=0.03, max_grad_norm=0.3, weight_decay=0.001,
            gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
            logging_steps=settings["logging_steps"], save_strategy="steps", save_steps=settings["save_steps"],
            save_total_limit=1, report_to="none", remove_unused_columns=False, disable_tqdm=True,
            use_cpu=cpu, bf16=not cpu, ddp_find_unused_parameters=True)
        if arguments.world_size != context.get_world_size():
            raise RuntimeError(f"the trainer sees {arguments.world_size} processes and Ray started "
                               f"{context.get_world_size()}: each would train on its own")

        callbacks = [RayTrainReportCallback()]
        if run_id:
            callbacks.append(tracking.trainer_callback(run_id))
        trainer = prepare_trainer(transformers.Trainer(
            model=model, args=arguments, train_dataset=Crops(settings["rows"], settings["crops_dir"]),
            data_collator=lambda examples: collate(processor, examples), callbacks=callbacks))
        with step("train"):
            result = trainer.train(resume_from_checkpoint=str(Path(directory, "checkpoint")) if previous else None)

    with step("save_adapter"), tempfile.TemporaryDirectory() as final:
        if first:
            trainer.model.save_pretrained(Path(final, "adapter"))
        ray.train.report(dict(result.metrics), checkpoint=Checkpoint.from_directory(final) if first else None)
    tracking.flush()


def copy_adapter(source, target):
    """Copy the adapter out of the checkpoint, leaving an identical one untouched.

    Predictions are refused when they are older than the adapter, so a repeated run must not renew it.
    """
    source, target = Path(source), Path(target)
    weights = target / ADAPTER_WEIGHTS
    if weights.exists() and filecmp.cmp(source / ADAPTER_WEIGHTS, weights, shallow=False):
        return
    shutil.copytree(source, target, dirs_exist_ok=True, copy_function=shutil.copy)  # new times, not the checkpoint's


def train(args):
    from ray.train import CheckpointConfig, FailureConfig, RunConfig, ScalingConfig
    from ray.train.torch import TorchTrainer

    rows = load_rows(args)
    run_name = args.run_name or f"{Path(args.adapter).name}-{time.strftime('%Y%m%d-%H%M%S')}"
    storage = args.storage_path if "://" in args.storage_path else str(Path(args.storage_path).resolve())
    settings = {
        "model_id": args.model_id or MODEL, "epochs": args.epochs, "max_steps": args.max_steps, "lr": args.lr,
        "seed": args.seed, "per_class": args.per_class, "batch_size": args.batch_size, "grad_accum": args.grad_accum,
        "rank": args.rank, "target_modules": args.target_modules, "load_in_4bit": args.load_in_4bit,
        "cpu": args.cpu, "logging_steps": args.logging_steps, "save_steps": args.save_steps,
        "crops_dir": str(Path(args.crops_dir).resolve())}
    recorded = {**settings, "crops": len(rows), "workers": args.num_workers, "ray_run": run_name}
    print(f"{settings['model_id']}: {len(rows)} crops, {args.num_workers} workers, run {run_name}", flush=True)

    start_ray()
    with tracking.run(run_name, recorded, tags={"kind": "train", "backend": "ray"}) as run_id:
        trainer = TorchTrainer(
            train_loop, train_loop_config={**settings, "rows": rows, "run_id": run_id},
            scaling_config=ScalingConfig(num_workers=args.num_workers, use_gpu=not args.cpu),
            run_config=RunConfig(
                name=run_name, storage_path=storage, failure_config=FailureConfig(max_failures=args.max_failures),
                checkpoint_config=CheckpointConfig(num_to_keep=2)))
        with tracking.span("ray_fit", {"run": run_name, "workers": args.num_workers}):
            result = trainer.fit()
        with result.checkpoint.as_directory() as directory:
            copy_adapter(Path(directory, "adapter"), args.adapter)

        summary = dict(recorded)
        metrics = result.metrics or {}
        if "train_runtime" in metrics:
            summary["minutes"] = round(metrics["train_runtime"] / 60, 2)
            tracking.log_metrics({"minutes": summary["minutes"], "train_loss": metrics.get("train_loss")})
            Path(args.adapter, "training.json").write_text(json.dumps(summary, indent=2) + "\n")
        tracking.log_adapter(args.adapter)
    print(json.dumps(summary, indent=2))
    print(f"adapter in {args.adapter}")


class Classifier:
    """One copy of the model, run as a Ray actor."""

    def __init__(self, model_id, adapter, crops_dir, four_bit, cpu, run_id):
        import torch
        import transformers

        tracking.connect()
        self.crops_dir, self.run_id = Path(crops_dir), run_id
        device = torch.device("cpu" if cpu else "cuda")
        self.processor = transformers.AutoProcessor.from_pretrained(model_id)
        model = load_model(model_id, four_bit, device)
        if adapter:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter)
        self.model = (model if four_bit else model.to(device)).eval()

    def answer(self, row):
        import torch

        where = {"host": socket.gethostname(), "pid": os.getpid()}
        with tracking.span("predict_crop", {"file": row["file"]}, where, run_id=self.run_id) as done:
            start = time.time()
            image = load_image(self.crops_dir / row["file"])
            text = self.processor.apply_chat_template(messages(image), add_generation_prompt=True, tokenize=False)
            inputs = self.processor(images=image, text=text, add_special_tokens=False, return_tensors="pt")
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)  # the dtype applies to the pixels only
            with torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=20, do_sample=False)
            reply = self.processor.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            seconds = time.time() - start
            done(label=parse_label(reply), reply=reply)
        return row, parse_label(reply), reply, seconds

    def close(self):
        tracking.flush()


def base_model(args):
    """The model asked for, else the one the adapter was trained on."""
    if args.model_id or not args.adapter:
        return args.model_id or MODEL
    return json.loads(Path(args.adapter, "adapter_config.json").read_text())["base_model_name_or_path"]


def predict(args):
    model_id = base_model(args)
    adapter = str(Path(args.adapter).resolve()) if args.adapter else None
    name = Path(adapter).name if adapter else f"{slugify(model_id)}-base"
    out = Path(args.out or f"outputs/hf__{name}__{args.split}.jsonl")
    if adapter:
        check_not_stale(out, Path(adapter, ADAPTER_WEIGHTS))
    crops_dir = str(Path(args.crops_dir).resolve())

    def answers(todo):
        if not todo:
            return
        import ray
        from ray.util import ActorPool

        start_ray()
        remote = ray.remote(num_gpus=0 if args.cpu else 1)(Classifier)
        actors = [remote.remote(model_id, adapter, crops_dir, args.load_in_4bit, args.cpu, tracking.active_run_id())
                  for _ in range(min(args.num_workers, len(todo)))]
        yield from ActorPool(actors).map(lambda actor, row: actor.answer.remote(row), todo)
        ray.get([actor.close.remote() for actor in actors])

    write(load_rows(args), out, answers, info={
        "model": model_id, "adapter": args.adapter or "none", "split": args.split, "workers": args.num_workers})


def ray_parser():
    parser = build_parser()
    parser.description = __doc__
    commands = parser._subparsers._group_actions[0].choices
    for command in commands.values():
        command.add_argument("--model-id", help=f"a Hugging Face model (default: the adapter's, or {MODEL})")
        command.add_argument("--num-workers", type=int, default=1, help="copies of the model, one per GPU")
        command.add_argument("--load-in-4bit", action="store_true", help="4-bit weights (NVIDIA only)")
        command.add_argument("--cpu", action="store_true", help="no GPUs, for trying it out")
    training = commands["train"]
    training.set_defaults(adapter=ADAPTER)
    training.add_argument("--storage-path", default="outputs/ray",
                          help="where checkpoints go; with several machines, a shared folder or s3://...")
    training.add_argument("--run-name", help="give an earlier run's name to continue it")
    training.add_argument("--batch-size", type=int, default=1, help="crops per worker per forward pass")
    training.add_argument("--grad-accum", type=int, default=4)
    training.add_argument("--rank", type=int, default=16, help="LoRA rank")
    training.add_argument("--target-modules", nargs="+", default=TARGET_MODULES, help="names of the layers to adapt")
    training.add_argument("--max-steps", type=int, default=-1, help="stop after this many optimizer steps")
    training.add_argument("--logging-steps", type=int, default=10)
    training.add_argument("--save-steps", type=int, default=100, help="steps between checkpoints")
    training.add_argument("--max-failures", type=int, default=3, help="restarts after a worker fails")
    return parser


def main():
    parser = ray_parser()
    args = parser.parse_args()
    if args.command == "train" and args.split != "train":
        parser.error("train only on the train split: val and test are for scoring")
    {"train": train, "predict": predict}[args.command](args)


if __name__ == "__main__":
    main()
