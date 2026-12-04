"""Zero-shot damage-type classification with CLIP, BLIP and Florence-2 through transformers.

None of the three follows the instruction prompt classify.py uses, so each one scores the six
descriptions below against the crop, and the highest score wins:
  clip      image-text similarity
  blip      probability that the text matches the image (image-text matching head)
  florence  likelihood of the description as the image's caption
The wording of the descriptions affects the results. Needs requirements-gpu.txt. Output has the same
form as classify.py's, so score.py compares them.
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from classify import add_sample_args, load_rows, run, slugify
from prepare_crops import LABELS

MODELS = {
    "clip": "openai/clip-vit-large-patch14",
    "blip": "Salesforce/blip-itm-large-coco",
    "florence": "florence-community/Florence-2-large",
}
DESCRIPTIONS = {
    "dent": "a dent in a car",
    "scratch": "a scratch on a car",
    "crack": "a crack in a car body",
    "glass shatter": "shattered glass on a car",
    "lamp broken": "a broken car lamp",
    "tire flat": "a flat car tire",
}
TEXTS = [f"a photo of {DESCRIPTIONS[label]}" for label in LABELS]


def best_label(scores):
    """The label with the highest score; scores are in the order of LABELS."""
    return LABELS[max(range(len(LABELS)), key=scores.__getitem__)]


def load_scorer(family, model_id, device):
    """Return score(image) -> one number per label."""
    import torch
    import transformers

    classes = {"clip": "CLIPModel", "blip": "BlipForImageTextRetrieval",
               "florence": "Florence2ForConditionalGeneration"}
    processor = transformers.AutoProcessor.from_pretrained(model_id)
    model = getattr(transformers, classes[family]).from_pretrained(model_id, dtype=torch.float32)
    model = model.to(device).eval()

    def clip(image):
        inputs = processor(text=TEXTS, images=image, return_tensors="pt", padding=True).to(device)
        return model(**inputs).logits_per_image[0].softmax(-1).tolist()

    def blip(image):
        inputs = processor(images=[image] * len(TEXTS), text=TEXTS, return_tensors="pt", padding=True).to(device)
        return model(**inputs, use_itm_head=True).itm_score.softmax(-1)[:, 1].tolist()

    def florence(image):
        inputs = processor(text="<CAPTION>", images=image, return_tensors="pt").to(device)
        scores = []
        for text in TEXTS:
            target = processor.tokenizer(text, return_tensors="pt").input_ids.to(device)
            scores.append(-model(**inputs, labels=target).loss.item())  # mean log-likelihood per token
        return scores

    scorer = {"clip": clip, "blip": blip, "florence": florence}[family]
    return torch.inference_mode()(scorer)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--model-id", help="another Hugging Face checkpoint of the same family")
    add_sample_args(parser)
    args = parser.parse_args()
    model_id = args.model_id or MODELS[args.model]

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{model_id} on {device}", flush=True)
    score = load_scorer(args.model, model_id, device)

    def predict(row):
        with Image.open(Path(args.crops_dir) / row["file"]) as image:
            scores = score(image.convert("RGB"))
        return best_label(scores), json.dumps({l: round(s, 4) for l, s in zip(LABELS, scores)})

    run(load_rows(args), args.out or f"outputs/hf__{slugify(model_id)}__{args.split}.jsonl", predict,
        info={"model": model_id, "family": args.model, "split": args.split})


if __name__ == "__main__":
    main()
