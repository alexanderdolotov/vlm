# Car damage classification on CarDD

Compare approaches to naming the damage in a close-up of a car: **dent, scratch, crack, glass shatter,
lamp broken, tire flat**. The data is [CarDD](https://cardd-ustc.github.io/), with its published train,
validation and test splits.

**Status:** data preparation and scoring work and are tested. No model has been run through the pipeline
yet, so the model commands below are untried.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Data

CarDD is not included here. Request it from the authors through the
[project page](https://cardd-ustc.github.io/) and unpack it into `CarDD_release/`. It is licensed for
non-commercial research and education, and the photos belong to Flickr and Shutterstock: do not commit
or redistribute it, or anything cut from it. `.gitignore` covers the usual places.

```bash
.venv/bin/python prepare_crops.py     # one crop per annotated damage -> data/crops/
```

## Models

Everything that runs a model runs through Docker.

### Apple Silicon Mac: Docker Model Runner

Ordinary containers on macOS cannot use the GPU. Docker Model Runner can.

```bash
docker desktop enable model-runner --tcp 12434
docker model pull ai/gemma4:e4b
.venv/bin/python classify.py --backend dmr --model ai/gemma4:e4b --per-class 20
```

### Linux with an NVIDIA GPU: Ollama

```bash
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
docker compose exec ollama ollama pull gemma4:e2b-it-qat
.venv/bin/python classify.py --backend ollama --model gemma4:e2b-it-qat --per-class 20
```

Without the GPU file (`docker compose up -d`) the same service runs on the CPU, which is enough for a
smoke test. To use an Ollama server on another machine, set `OLLAMA_URL` in `.env`.

### OpenRouter

Set `OPENROUTER_API_KEY` in `.env`. This uploads CarDD photos to a third party, so check the dataset
licence first; the script refuses to run without `--confirm-upload`.

### Models to try first

| Docker Model Runner | Ollama | Download |
|---|---|---|
| `ai/gemma4:e2b` | `gemma4:e2b-it-qat` | about 4 GB |
| `ai/qwen3.5:4b` | `qwen3.5:4b` | about 3.5 GB |
| `ai/gemma4:e4b` | `gemma4:e4b-it-qat` | about 6 GB |
| `ai/qwen3.5:9b` | `qwen3.5:9b` | about 6.6 GB |
| `ai/gemma4:12b` | `gemma4:12b-it-qat` | about 7.5 GB |

On an 8 GB GPU, expect the larger ones to be tight or to spill onto the CPU.

## Score

```bash
.venv/bin/python score.py outputs/*.jsonl
```

Reports accuracy and macro F1 with 95% intervals (resampling whole photos), per-class results, a
confusion matrix and the always-guess-the-majority baseline.

Choose models and prompts on `val`. Keep `test` for the final comparison. `--per-class` gives a balanced
sample, so its scores are not comparable with full-split scores.

## Approaches to compare

1. Vision-language model, zero-shot (`classify.py`)
2. Pretrained CNN or ViT, fine-tuned
3. SigLIP, zero-shot and linear probe
4. Vision-language model with a QLoRA fine-tune (Unsloth, in Docker, on the GPU machine)
5. Later: find and classify on whole photos (detection or segmentation)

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
