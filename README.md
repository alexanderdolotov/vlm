# Car damage classification on CarDD

Compare approaches to naming the damage in a close-up of a car: **dent, scratch, crack, glass shatter,
lamp broken, tire flat**. The data is [CarDD](https://cardd-ustc.github.io/), with its published train,
validation and test splits.

**Status:** seven models have been compared zero-shot on a sample of validation crops (below). The
fine-tune has not started.

## Results

Zero-shot, 3 December 2026. All seven models saw the same 120 validation crops: 20 of each type, from
117 photos. Five ran on an **NVIDIA RTX 5060 Ti (8 GB)**. GPT-4o and Gemini ran in the cloud through
OpenRouter, called from the same server.

| Model | Runs on | Asked with | Accuracy (95% interval) | Macro F1 (95% interval) | Seconds a crop |
|---|---|---|---|---|---:|
| Gemini `google/gemini-3.8-flash` | cloud | prompt | **0.917** (0.863 to 0.960) | **0.915** (0.861 to 0.960) | 3.09 |
| GPT-4o `openai/gpt-4o` | cloud | prompt | 0.842 (0.778 to 0.902) | 0.840 (0.764 to 0.895) | 1.45 |
| BLIP `Salesforce/blip-itm-large-coco` | server GPU | six descriptions | 0.767 (0.692 to 0.842) | 0.765 (0.691 to 0.831) | 0.29 |
| CLIP `openai/clip-vit-large-patch14` | server GPU | six descriptions | 0.767 (0.690 to 0.841) | 0.765 (0.679 to 0.834) | 0.04 |
| Gemma 4 `gemma4:e2b-it-qat` | server GPU | prompt | 0.667 (0.577 to 0.752) | 0.658 (0.571 to 0.734) | 0.16 |
| LLaVA `llava:7b` | server GPU | prompt | 0.625 (0.538 to 0.708) | 0.584 (0.516 to 0.638) | 0.79 |
| Florence-2 `florence-community/Florence-2-large` | server GPU | six descriptions | 0.442 (0.358 to 0.530) | 0.378 (0.308 to 0.438) | 1.17 |
| Always "dent" | | | 0.167 | 0.048 | |

F1 by damage type:

| Type | Gemini | GPT-4o | BLIP | CLIP | Gemma 4 | LLaVA | Florence-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dent | **0.850** | 0.791 | 0.605 | 0.571 | 0.571 | 0.429 | 0.380 |
| scratch | **0.811** | 0.739 | 0.636 | 0.647 | 0.732 | 0.625 | 0.000 |
| crack | **0.905** | 0.850 | 0.783 | 0.621 | 0.476 | 0.612 | 0.400 |
| glass shatter | 0.976 | **1.000** | **1.000** | 0.889 | 0.851 | 0.889 | 0.870 |
| lamp broken | **0.950** | 0.687 | 0.621 | 0.889 | 0.462 | 0.000 | 0.000 |
| tire flat | **1.000** | 0.974 | 0.947 | 0.974 | 0.857 | 0.947 | 0.621 |

Confusion matrices are in [RESULTS.md](RESULTS.md).

What the numbers say (differences are in accuracy, compared crop by crop, with 95% intervals):

- **Gemini 3.8 Flash is first.** It leads GPT-4o by 0.075 (+0.01 to +0.15), and CLIP and BLIP by 0.15
  (the whole interval is above +0.07).
- **GPT-4o is not clearly ahead of the best local models.** Its lead of 0.075 has an interval of -0.02
  to +0.16 over CLIP and 0.00 to +0.15 over BLIP.
- **Both cloud models are well ahead of Gemma 4 E2B:** Gemini by 0.25, GPT-4o by 0.175.
- **Among local models,** CLIP and BLIP tie. BLIP's lead over Gemma holds up (+0.02 to +0.18); CLIP's is
  borderline (-0.01 to +0.21). Gemma and LLaVA cannot be told apart (-0.06 to +0.14).
- **Dent, scratch and crack are the hard types.** Of those 60 crops, Gemini and GPT-4o got 51 each, BLIP
  45, Gemma 39, CLIP and LLaVA 37 each, and Florence-2 24.
- **Broken lamps separate the models.** Of 20, Gemini found 19, CLIP 16, GPT-4o 11, BLIP 9, Gemma 6, and
  LLaVA and Florence-2 none.
- **All seven found all 20 broken windows.** This may be recognising the part rather than the damage (see
  [About the data](#about-the-data)).
- **Florence-2's low score is largely down to how it was scored.** It answered "dent" for 80 of 120
  crops: the script ranks captions by likelihood, and the dent caption scores highest on average. Taking
  each caption's average off its score gives accuracy 0.683, but that tunes on the crops being scored, so
  it is a diagnosis and not a result.

Read them with these limits:

- The sample is small and balanced. Do not compare these numbers with full-split scores.
- The prompt and image enlargement (`--upscale 896`) used for the four prompted models were chosen in
  early trials with Gemma on these same crops. The six descriptions were written before any run and have
  not been changed.
- The photos are public, and nothing here rules out that a model saw them in training.
- Times are not a like-for-like comparison: cloud times include the network and the provider, and LLaVA
  ran 7% on the CPU.

## Setup

Code is written and tested on a Mac; models run on a Linux server with the GPU. On either:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Data

CarDD is not included here. Request it from the authors through the
[project page](https://cardd-ustc.github.io/) and unpack it into `CarDD_release/`. Its [licence](https://cardd-ustc.github.io/docs/CarDD_license.pdf) is for research (commercial use needs
the authors' authorisation), and it forbids passing any part of the dataset to third parties without that
authorisation. The photos belong to Flickr and Shutterstock: do not commit or redistribute them, or
anything cut from them. `.gitignore` covers the usual places.

```bash
.venv/bin/python prepare_crops.py     # one crop per annotated damage -> data/crops/
```

## Models

### Ollama on the GPU server

Ollama is installed directly on the server (Gemma 4 needs version 0.30.5 or newer). Copy the code from the
Mac:

```bash
scp -r .gitignore .env.example README.md requirements.txt requirements-gpu.txt pytest.ini backends.py classify.py classify_hf.py prepare_crops.py score.py tests <user>@<server>:/data/vlm/
```

Then, on the server:

```bash
cd /data/vlm && . .venv/bin/activate
ollama pull gemma4:e2b-it-qat
python classify.py --backend ollama --model gemma4:e2b-it-qat --per-class 20 --upscale 896
ollama ps                             # PROCESSOR should say 100% GPU
python score.py outputs/ollama__gemma4-e2b-it-qat__val__plain__up896.jsonl
```

An interrupted run resumes where it stopped. `ollama stop <model>` frees the GPU memory, which matters
before training. To use an Ollama server on another machine, set `OLLAMA_URL` in `.env`.

From early trials, worth keeping:

- Send the image before the text (the OpenRouter request does).
- Enlarge small crops with `--upscale 896`; some get so few image tokens that the model does not see them.
- `--prompt priority` adds the annotators' rule for mixed damage. It scored lower than the default.

### CLIP, BLIP and Florence-2

These run through `transformers` on the GPU server, so nothing leaves it.

```bash
pip install -r requirements-gpu.txt
for m in clip blip florence; do python classify_hf.py --model $m --per-class 20; done
```

None of them follows an instruction prompt, so each scores six fixed descriptions against the crop (see
`classify_hf.py`). Their results depend on that wording.

### LLaVA

```bash
ollama pull llava:7b
python classify.py --backend ollama --model llava:7b --per-class 20 --upscale 896
```

### OpenRouter (GPT-4o, Gemini)

These run from the GPU server too, so the uploads do not go through the Mac's connection. Set
`OPENROUTER_API_KEY` in `.env` on the Mac and copy it over once:

```bash
scp .env <user>@<server>:/data/vlm/.env      # then on the server: chmod 600 /data/vlm/.env
```

Requests are limited to providers that do not collect inputs
(OpenRouter's `data_collection: deny`).
The GPT-4o and Gemini results above come from the command below.

**Do not send CarDD crops without the PIC Lab's authorisation:** this passes them to third parties, which
the licence forbids otherwise. The script refuses to run without `--confirm-upload`.

On the server:

```bash
for m in openai/gpt-4o google/gemini-3.8-flash; do
  python classify.py --backend openrouter --model $m --per-class 20 --upscale 896 --confirm-upload
done
```

### Other Ollama models

| Model | Download |
|---|---|
| `qwen3.5:4b` | about 3.5 GB |
| `gemma4:e4b-it-qat` | about 6 GB |
| `qwen3.5:9b` | about 6.6 GB |
| `gemma4:12b-it-qat` | about 7.5 GB |

On an 8 GB card the larger ones may not fit; check `ollama ps`.

## Score

To keep track of the comparison, gather the predictions on the Mac, where `outputs/` is git-ignored, and
write the scores to `RESULTS.md`:

```bash
scp '<user>@<server>:/data/vlm/outputs/o*__val__plain__up896.jsonl' '<user>@<server>:/data/vlm/outputs/hf__*__val.jsonl' outputs/
.venv/bin/python score.py outputs/o*__val__plain__up896.jsonl outputs/hf__*__val.jsonl --save RESULTS.md
```

The first pattern matches the Ollama and OpenRouter runs with the default prompt. `RESULTS.md` holds
scores only, so it can be committed.

Reports accuracy and macro F1 with 95% intervals (resampling whole photos), per-class results, a
confusion matrix and the always-guess-the-majority baseline.

Choose models and prompts on `val`. Keep `test` for the final comparison. `--per-class` gives a balanced
sample, so its scores are not comparable with full-split scores.

## Plan

1. Zero-shot comparison of seven models: done, above.
2. Fine-tune Gemma 4 E2B with Unsloth (LoRA) on the GPU server and compare on the same crops. It starts
   at 0.667 accuracy; the best local score is 0.767 (CLIP, BLIP) and the best overall 0.917 (Gemini).
3. Later: a fine-tuned CNN or ViT, SigLIP zero-shot and linear probe, and finding and classifying damage
   on whole photos (detection or segmentation).

## About the data

| Type | Train | Val | Test |
|---|---:|---:|---:|
| dent | 1,806 | 501 | 236 |
| scratch | 2,560 | 728 | 307 |
| crack | 651 | 177 | 70 |
| glass shatter | 475 | 135 | 71 |
| lamp broken | 494 | 141 | 69 |
| tire flat | 225 | 62 | 32 |
| **instances** | **6,211** | **1,744** | **785** |
| photos | 2,816 | 810 | 374 |

- **Possible shortcut:** in the samples inspected, glass shatter, lamp broken and tire flat outline the
  whole window, lamp or wheel. A classifier may score well by recognising the part. Intact parts are
  needed as a "no damage" class to test this.
- **Overlap:** dent, scratch and crack are often mixed. The annotators' priority was crack over dent over
  scratch, so a scraped dent is labelled dent.
- **No undamaged photos:** every image has at least one annotation.
- **Differences from the paper:** this release has 8,740 instances (the paper says over 9,000), and
  `image_info.xlsx` has no damage severity column.
- **Near-duplicates:** a perceptual-hash check found 2 train/validation pairs and none involving test.
  It would not catch the same car photographed from another angle.

## Citation

X. Wang, W. Li, Z. Wu, "CarDD: A New Dataset for Vision-based Car Damage Detection," *IEEE Transactions
on Intelligent Transportation Systems*, 24(7):7202-7214, 2023. doi:10.1109/TITS.2023.3258480
