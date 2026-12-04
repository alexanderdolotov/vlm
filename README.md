# Car damage classification on CarDD

Compare approaches to naming the damage in a close-up of a car: **dent, scratch, crack, glass shatter,
lamp broken, tire flat**. The data is [CarDD](https://cardd-ustc.github.io/), with its published train,
validation and test splits.

**Status:** data preparation and scoring work and are tested. One model has been run on CarDD, zero-shot,
on an RTX 5060 Ti 8 GB (below). Scripts for the comparison models are ready but have no CarDD results yet.
The fine-tune has not started.

## First results

`gemma4:e2b-it-qat`, zero-shot, on an **NVIDIA RTX 5060 Ti (8 GB)** with Ollama 0.40.19, 3 December 2026.
Default prompt, `--upscale 896`, 120 validation crops: 20 of each type, from 117 photos.

| | Gemma 4 E2B | Always "dent" |
|---|---:|---:|
| Accuracy | **0.667** (95% interval 0.577 to 0.752) | 0.167 |
| Macro F1 | **0.658** (95% interval 0.571 to 0.734) | 0.048 |

Median 0.16 seconds a crop. The loaded model took 1.9 GB and ran 100% on the GPU.

| Type | Precision | Recall | F1 | Crops |
|---|---:|---:|---:|---:|
| dent | 0.483 | 0.700 | 0.571 | 20 |
| scratch | 0.714 | 0.750 | 0.732 | 20 |
| crack | 0.455 | 0.500 | 0.476 | 20 |
| glass shatter | 0.741 | 1.000 | 0.851 | 20 |
| lamp broken | 1.000 | 0.300 | 0.462 | 20 |
| tire flat | 1.000 | 0.750 | 0.857 | 20 |

Confusion matrix (rows are the true type, columns the prediction; no reply was unreadable):

| | dent | scratch | crack | glass shatter | lamp broken | tire flat |
|---|---:|---:|---:|---:|---:|---:|
| **dent** | **14** | 5 | 1 | 0 | 0 | 0 |
| **scratch** | 1 | **15** | 4 | 0 | 0 | 0 |
| **crack** | 9 | 1 | **10** | 0 | 0 | 0 |
| **glass shatter** | 0 | 0 | 0 | **20** | 0 | 0 |
| **lamp broken** | 1 | 0 | 6 | 7 | **6** | 0 |
| **tire flat** | 4 | 0 | 1 | 0 | 0 | **15** |

- The weakest types are lamp broken (14 of 20 missed, mostly called glass shatter or crack) and crack
  (9 of 20 called dent).
- All 20 broken windows were found, but see the possible shortcut under [About the data](#about-the-data).
- This is a small, balanced sample. Compare other models on the same crops (same `--per-class` and
  `--seed`), and do not compare these numbers with full-split scores.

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

Set `OPENROUTER_API_KEY` in `.env`. Requests are limited to providers that do not collect inputs
(OpenRouter's `data_collection: deny`).
The request has been tested with a drawn picture on `openai/gpt-4o` and `google/gemini-3.8-flash`.

**Do not send CarDD crops without the PIC Lab's authorisation:** this passes them to third parties, which
the licence forbids otherwise. The script refuses to run without `--confirm-upload`.

```bash
python classify.py --backend openrouter --model openai/gpt-4o --per-class 20 --upscale 896 --confirm-upload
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

```bash
.venv/bin/python score.py outputs/*.jsonl
```

Reports accuracy and macro F1 with 95% intervals (resampling whole photos), per-class results, a
confusion matrix and the always-guess-the-majority baseline.

Choose models and prompts on `val`. Keep `test` for the final comparison. `--per-class` gives a balanced
sample, so its scores are not comparable with full-split scores.

## Plan

1. Zero-shot Gemma 4 E2B on the GPU server: done, above.
2. Confusion matrices for other models on the same 120 crops. On the server: LLaVA, CLIP, BLIP and
   Florence-2. In the cloud: GPT-4o and Gemini, once the PIC Lab has authorised the upload.
3. Fine-tune Gemma 4 E2B with Unsloth (LoRA) on the GPU server and compare on the same crops.
4. Later: a fine-tuned CNN or ViT, SigLIP zero-shot and linear probe, and finding and classifying damage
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
