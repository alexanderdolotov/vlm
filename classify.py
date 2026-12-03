"""Zero-shot damage-type classification of crops with a vision model.

Appends one JSON line per crop to outputs/, so an interrupted run resumes where it stopped.
Use the val split while changing prompts and models; keep test for the final comparison.
"""
import argparse
import csv
import json
import random
import re
import time
from pathlib import Path

import backends
from prepare_crops import LABELS, SPLITS

PROMPT = (
    "This is a close-up of one damaged area on a car. Which type of damage is it?\n"
    f"Choose exactly one of: {', '.join(LABELS)}.\n"
    "If several are present, prefer crack over dent, and dent over scratch.\n"
    'Reply with JSON only: {"label": "<one of the types>"}'
)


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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", choices=backends.BACKENDS, default="ollama")
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", choices=SPLITS, default="val")
    parser.add_argument("--per-class", type=int, help="at most this many crops of each type")
    parser.add_argument("--limit", type=int, help="at most this many crops in total")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--crops-dir", default="data/crops")
    parser.add_argument("--out", help="predictions file (default: named after backend, model and split)")
    parser.add_argument("--confirm-upload", action="store_true",
                        help="required for openrouter: you have checked the dataset licence allows the upload")
    args = parser.parse_args()
    if args.backend == "openrouter" and not args.confirm_upload:
        parser.error("openrouter sends CarDD images to a third party; check the licence, then add --confirm-upload")

    backends.load_env()
    crops = Path(args.crops_dir)
    with open(crops / "manifest.csv", newline="") as f:
        rows = sample(list(csv.DictReader(f)), args.split, args.per_class, args.limit, args.seed)

    slug = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
    out = Path(args.out or f"outputs/{args.backend}__{slug}__{args.split}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["file"] for line in out.read_text().splitlines()} if out.exists() else set()
    todo = [r for r in rows if r["file"] not in done]
    print(f"{len(rows)} crops, {len(rows) - len(todo)} already done -> {out}")

    with open(out, "a") as f:
        for number, row in enumerate(todo, 1):
            start = time.time()
            reply = backends.ask(args.backend, args.model, PROMPT, (crops / row["file"]).read_bytes())
            record = {
                "file": row["file"], "image_id": row["image_id"], "label": row["label"],
                "pred": parse_label(reply), "reply": reply, "seconds": round(time.time() - start, 2)}
            f.write(json.dumps(record) + "\n")
            f.flush()
            if number % 10 == 0 or number == len(todo):
                print(f"  {number}/{len(todo)} ({record['seconds']}s for the last one)")


if __name__ == "__main__":
    main()
