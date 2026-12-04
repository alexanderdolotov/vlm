"""Zero-shot damage-type classification of crops with a vision model.

Appends one JSON line per crop to outputs/, so an interrupted run resumes where it stopped.
Use the val split while changing prompts and models; keep test for the final comparison.
"""
import argparse
import csv
import io
import json
import random
import re
import time
from pathlib import Path

from PIL import Image

import backends
import score
import tracking
from prepare_crops import LABELS, SPLITS

_QUESTION = (
    "This is a close-up of one damaged area on a car. Which type of damage is it?\n"
    f"Choose exactly one of: {', '.join(LABELS)}.\n"
)
_FORMAT = 'Reply with JSON only: {"label": "<one of the types>"}'
PROMPTS = {
    "plain": _QUESTION + _FORMAT,
    # adds the annotators' rule for mixed damage
    "priority": _QUESTION + "If several are present, prefer crack over dent, and dent over scratch.\n" + _FORMAT,
}


def parse_label(text):
    """The label a reply names, or "invalid" if it names none or several."""
    def normalize(value):
        return " ".join(str(value).lower().replace("_", " ").split())

    for chunk in re.findall(r"\{[^{}]*\}", text):
        try:
            value = normalize(json.loads(chunk)["label"])
        except (ValueError, KeyError, TypeError):
            continue
        return value if value in LABELS else "invalid"
    found = [label for label in LABELS if re.search(rf"\b{label}\b", normalize(text))]
    return found[0] if len(found) == 1 else "invalid"


def image_bytes(path, long_side=0):
    """The crop as JPEG bytes, first enlarged so its longer side is at least `long_side`.

    Some engines spend image tokens in proportion to pixel size and barely see a small crop.
    """
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        scale = long_side / max(image.size)
        if scale <= 1:
            return data
        buffer = io.BytesIO()
        size = (round(image.width * scale), round(image.height * scale))
        image.resize(size, Image.LANCZOS).save(buffer, "JPEG", quality=95)
    return buffer.getvalue()


def sample(rows, split, per_class=None, limit=None, seed=0):
    """Rows of one split in a fixed random order, optionally capped per class and overall."""
    chosen = [r for r in rows if r["split"] == split]
    random.Random(seed).shuffle(chosen)
    if per_class:
        seen = {}
        balanced = []
        for row in chosen:
            seen[row["label"]] = seen.get(row["label"], 0) + 1
            if seen[row["label"]] <= per_class:
                balanced.append(row)
        chosen = balanced
    return chosen[:limit] if limit else chosen


def add_sample_args(parser):
    """The options that choose which crops to run, shared so that models can be compared."""
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--per-class", type=int, help="at most this many crops of each type")
    parser.add_argument("--limit", type=int, help="at most this many crops in total")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crops-dir", default="data/crops")
    parser.add_argument("--out", help="predictions file (default: named after backend, model and split)")


def load_rows(args):
    with open(Path(args.crops_dir) / "manifest.csv", newline="") as f:
        return sample(list(csv.DictReader(f)), args.split, args.per_class, args.limit, args.seed)


def slugify(name):
    return re.sub(r"[^A-Za-z0-9.-]+", "-", name)


def read_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def write(rows, out, answers, info=None):
    """Append a JSON line to `out` for every row it lacks; answers(todo) yields (row, label, reply, seconds).

    With MLflow on, this is a run holding the settings in `info`, the scores of all of `out`, and `out`.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {record["file"] for record in read_records(out)} if out.exists() else set()
    todo = [r for r in rows if r["file"] not in done]
    print(f"{len(rows)} crops, {len(rows) - len(todo)} already done -> {out}", flush=True)

    params = {**(info or {}), "out": out.name, "crops": len(rows), "already_done": len(rows) - len(todo)}
    with tracking.run(out.stem, params, tags={"kind": "predict"}) as run_id:
        with open(out, "a") as f:
            for number, (row, pred, reply, seconds) in enumerate(answers(todo), 1):
                record = {
                    "file": row["file"], "image_id": row["image_id"], "label": row["label"],
                    "pred": pred, "reply": reply, "seconds": round(seconds, 2)}
                f.write(json.dumps(record) + "\n")
                f.flush()
                if number % 10 == 0 or number == len(todo):
                    print(f"  {number}/{len(todo)} ({record['seconds']}s for the last one)", flush=True)
        if run_id and (records := read_records(out)):
            tracking.log_metrics(score.metrics(records))
            tracking.log_artifact(out)


def run(rows, out, predict, info=None):
    """write() for a model that takes one crop at a time; predict(row) -> (label, raw reply)."""
    def answers(todo):
        for row in todo:
            with tracking.span("predict_crop", {"file": row["file"]}) as done:
                start = time.time()
                pred, reply = predict(row)
                seconds = time.time() - start
                done(label=pred, reply=reply)
            yield row, pred, reply, seconds

    write(rows, out, answers, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=backends.BACKENDS, default="ollama")
    parser.add_argument("--model", required=True)
    add_sample_args(parser)
    parser.add_argument("--prompt", choices=PROMPTS, default="plain")
    parser.add_argument("--upscale", type=int, default=0, metavar="PIXELS",
                        help="enlarge smaller crops until their longer side has this many pixels")
    parser.add_argument("--confirm-upload", action="store_true",
                        help="required for openrouter: you have checked the dataset licence allows the upload")
    args = parser.parse_args()
    if args.backend == "openrouter" and not args.confirm_upload:
        parser.error("openrouter sends CarDD images to a third party; check the licence, then add --confirm-upload")

    backends.load_env()
    suffix = f"__up{args.upscale}" if args.upscale else ""
    out = args.out or f"outputs/{args.backend}__{slugify(args.model)}__{args.split}__{args.prompt}{suffix}.jsonl"

    def predict(row):
        image = image_bytes(Path(args.crops_dir) / row["file"], args.upscale)
        reply = backends.ask(args.backend, args.model, PROMPTS[args.prompt], image)
        return parse_label(reply), reply

    run(load_rows(args), out, predict, info={
        "backend": args.backend, "model": args.model, "split": args.split,
        "prompt": args.prompt, "upscale": args.upscale})


if __name__ == "__main__":
    main()
