"""Train a small classifier on top of frozen CLIP image features (a "linear probe").

CLIP itself is not changed: each crop is turned into one vector once, and a logistic regression is
fitted to the vectors of the training crops. Its regularisation strength is chosen by
cross-validation inside the training split, with all crops of a photo in the same fold, so the crops
it is scored on play no part in that choice. By default it trains on the same crops as the Gemma
fine-tune (--train-per-class 500). Needs requirements-gpu.txt. Output has the same form as
classify.py's, so score.py compares them.
"""
import argparse
import csv
import json
import random
from pathlib import Path

from PIL import Image

from classify import add_sample_args, run, sample
from classify_hf import MODELS, best_label
from prepare_crops import LABELS

WEIGHT_DECAYS = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]


def folds(image_ids, k=5, seed=0):
    """A fold number per crop, the same for all crops of one photo."""
    photos = sorted(set(image_ids))
    random.Random(seed).shuffle(photos)
    fold_of = {photo: number % k for number, photo in enumerate(photos)}
    return [fold_of[photo] for photo in image_ids]


def embed(model, processor, paths, device, batch=32):
    """One unit-length CLIP vector per image file, on the CPU."""
    import torch

    vectors = []
    with torch.no_grad():
        for start in range(0, len(paths), batch):
            images = []
            for path in paths[start:start + batch]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            inputs = processor(images=images, return_tensors="pt").to(device)
            output = model.get_image_features(**inputs)
            # transformers 5 wraps the vectors in an output object; 4 returned them directly
            features = output if torch.is_tensor(output) else output.pooler_output
            vectors.append(torch.nn.functional.normalize(features.float(), dim=-1).cpu())
            print(f"  embedded {min(start + batch, len(paths))}/{len(paths)}", end="\r", flush=True)
    print()
    return torch.cat(vectors)


def fit(features, targets, weight_decay):
    """Multinomial logistic regression with an L2 penalty on the weights."""
    import torch

    layer = torch.nn.Linear(features.shape[1], len(LABELS))
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    optimizer = torch.optim.LBFGS(layer.parameters(), max_iter=1000, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(layer(features), targets) + weight_decay * layer.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return layer


def mean_recall(predicted, targets):
    """The share of each type that is found, averaged over types: rare types count as much as common ones."""
    recalls = [(predicted[targets == c] == c).float().mean().item() for c in targets.unique()]
    return sum(recalls) / len(recalls)


def choose_weight_decay(features, targets, fold_of):
    """The candidate with the best cross-validated mean recall, and all the scores."""
    import torch

    fold_of = torch.tensor(fold_of)
    scores = {}
    for weight_decay in WEIGHT_DECAYS:
        predicted = torch.empty_like(targets)
        for fold in fold_of.unique():
            held = fold_of == fold
            layer = fit(features[~held], targets[~held], weight_decay)
            with torch.no_grad():
                predicted[held] = layer(features[held]).argmax(-1)
        scores[weight_decay] = mean_recall(predicted, targets)
    return max(scores, key=scores.get), scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-id", default=MODELS["clip"])
    parser.add_argument("--train-per-class", type=int, default=500, help="training crops per type; 0 for all of them")
    add_sample_args(parser)
    args = parser.parse_args()
    if args.split == "train":
        parser.error("score on val or test: the classifier is fitted to the train split")

    import torch
    import transformers

    crops = Path(args.crops_dir)
    with open(crops / "manifest.csv", newline="") as f:
        manifest = list(csv.DictReader(f))
    train_rows = sample(manifest, "train", args.train_per_class or None, seed=args.seed)
    rows = sample(manifest, args.split, args.per_class, args.limit, args.seed)

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"{args.model_id} on {device}: {len(train_rows)} training crops, {len(rows)} to score", flush=True)
    processor = transformers.AutoImageProcessor.from_pretrained(args.model_id)
    model = transformers.CLIPModel.from_pretrained(args.model_id, dtype=torch.float32).to(device).eval()
    train_x = embed(model, processor, [crops / r["file"] for r in train_rows], device)
    test_x = embed(model, processor, [crops / r["file"] for r in rows], device)
    train_y = torch.tensor([LABELS.index(r["label"]) for r in train_rows])

    weight_decay, scores = choose_weight_decay(train_x, train_y, folds([r["image_id"] for r in train_rows]))
    for candidate, score in scores.items():
        print(f"  weight decay {candidate:g}: cross-validated mean recall {score:.3f}")
    print(f"using weight decay {weight_decay:g}")
    layer = fit(train_x, train_y, weight_decay)
    with torch.no_grad():
        probabilities = dict(zip((r["file"] for r in rows), layer(test_x).softmax(-1).tolist()))

    def predict(row):
        found = probabilities[row["file"]]
        return best_label(found), json.dumps({label: round(p, 4) for label, p in zip(LABELS, found)})

    size = args.train_per_class or "all"
    out = Path(args.out or f"outputs/hf__clip-linear-probe-{size}__{args.split}.jsonl")
    out.unlink(missing_ok=True)  # the classifier was just fitted again: nothing to resume
    run(rows, out, predict, info={
        "model": args.model_id, "split": args.split, "train_crops": len(train_rows), "weight_decay": weight_decay})


if __name__ == "__main__":
    main()
