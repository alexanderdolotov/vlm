# Car damage classification on CarDD

**Core conclusion: a small local model, trained to specialize, can perform very well for certain use
cases, even compared with large general-purpose LLMs.**

The use case here is naming the damage in a close-up of a car: **dent, scratch, crack, glass shatter,
lamp broken, tire flat** ([CarDD](https://cardd-ustc.github.io/) data, with its published train,
validation and test splits). Every model below saw the same 120 validation crops.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/accuracy-120-dark.svg">
  <img alt="Accuracy by model on the same 120 validation crops: Gemma 4 E2B, fine-tuned 0.975; Gemini 3.8 Flash 0.917; CLIP + classifier, 2,694 crops 0.883; CLIP + classifier, 6,211 crops 0.875; GPT-4o 0.842; CLIP, zero-shot 0.767; BLIP 0.767; Gemma 4 E2B, untrained (server) 0.667; Gemma 4 E2B, untrained (Mac) 0.642; LLaVA 7B 0.625; Florence-2 0.442." src="charts/accuracy-120-light.svg" width="880">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/f1-120-dark.svg">
  <img alt="Macro F1 by model on the same 120 validation crops: Gemma 4 E2B, fine-tuned 0.975; Gemini 3.8 Flash 0.915; CLIP + classifier, 2,694 crops 0.885; CLIP + classifier, 6,211 crops 0.877; GPT-4o 0.840; BLIP 0.765; CLIP, zero-shot 0.765; Gemma 4 E2B, untrained (server) 0.658; Gemma 4 E2B, untrained (Mac) 0.640; LLaVA 7B 0.584; Florence-2 0.378." src="charts/f1-120-light.svg" width="880">
</picture>

Confusion matrices and per-type scores are in [RESULTS.md](RESULTS.md). The main comparison:

| Model | Trained on CarDD | Runs | Accuracy |
|---|---|---|---:|
| Gemma 4 E2B, fine-tuned | yes | locally, on a MacBook Pro | **0.975** |
| Gemini 3.8 Flash | no | in the cloud | 0.917 |
| CLIP with a small classifier | yes | locally, on an 8 GB GPU | 0.883 |
| GPT-4o | no | in the cloud | 0.842 |
| Gemma 4 E2B, before training | no | locally, on a MacBook Pro | 0.642 |

- **Specializing made the difference.** About an hour of training on 2,694 labelled crops took the same
  small model from 0.642 to 0.975.
- **It came out ahead of both large models:** of GPT-4o by 0.133 (95% interval +0.067 to +0.205), and of
  Gemini by 0.058 (+0.008 to +0.111).
- **Even very light training was competitive:** the CLIP classifier cannot be told apart from Gemini or
  GPT-4o on these crops.
- **The images need not leave your own hardware,** which matters when they are private or licensed.

**How far to take it.** This is one narrow task with labelled examples to learn from, not a claim that
the small model is better in general; the large models had no training examples. The 120 crops also
flatter the fine-tuned model: averaged equally over the six types, it gets 0.934 on all 1,744
validation crops, not 0.975. The large models were run on the 120 only, so the margin over Gemini in
particular is uncertain. The test split has not been used.

## Results

### Models trained on CarDD

3 December 2026. Two ways of learning from the training split:

- **Gemma 4 E2B, fine-tuned:** one epoch of LoRA training with Unsloth on 2,694 crops (up to 500 of each
  type), on a Mac (M5 Pro, 24 GB).
- **CLIP linear probe:** a small classifier on frozen CLIP features, on the server (RTX 5060 Ti), trained
  once on the same 2,694 crops and once on all 6,211.

**All 1,744 validation crops** (810 photos); always answering "scratch" would get 0.417:

| Model | Training crops | Accuracy (95% interval) | Macro F1 (95% interval) |
|---|---:|---|---|
| Gemma 4 E2B, fine-tuned | 2,694 | **0.896** (0.883 to 0.911) | **0.929** (0.918 to 0.940) |
| CLIP linear probe | 2,694 | 0.833 (0.814 to 0.851) | 0.879 (0.864 to 0.892) |

**The 120 crops the zero-shot models saw:**

| Model | Training crops | Accuracy (95% interval) | Macro F1 (95% interval) |
|---|---:|---|---|
| Gemma 4 E2B, fine-tuned | 2,694 | **0.975** (0.949 to 1.000) | **0.975** (0.945 to 1.000) |
| Gemini 3.8 Flash, the best zero-shot model | none | 0.917 (0.863 to 0.960) | 0.915 (0.861 to 0.960) |
| CLIP linear probe | 2,694 | 0.883 (0.817 to 0.935) | 0.885 (0.821 to 0.936) |
| CLIP linear probe | 6,211 | 0.875 (0.808 to 0.932) | 0.877 (0.818 to 0.928) |
| Gemma 4 E2B on the Mac, before training | none | 0.642 (0.556 to 0.726) | 0.640 (0.551 to 0.719) |

F1 by type on all 1,744:

| Type | Gemma, fine-tuned | CLIP probe | Crops |
|---|---:|---:|---:|
| dent | **0.856** | 0.778 | 501 |
| scratch | **0.888** | 0.823 | 728 |
| crack | **0.877** | 0.793 | 177 |
| glass shatter | **0.993** | 0.989 | 135 |
| lamp broken | **0.968** | 0.925 | 141 |
| tire flat | **0.992** | 0.968 | 62 |

What the numbers say (differences in accuracy, crop by crop):

- **Fine-tuned Gemma beats the CLIP probe** by 0.063 on the full split (+0.044 to +0.082), and by 0.092 on
  the 120 (+0.033 to +0.154).
- **Training added a lot to both:** 0.33 to Gemma (+0.24 to +0.42), 0.12 to CLIP (+0.03 to +0.20).
- **More data did not help the CLIP probe:** 6,211 crops against 2,694 is -0.008 (-0.05 to +0.03).
- **The CLIP probe and Gemini cannot be told apart** on the 120 (-0.033, -0.085 to +0.017).
- **Dent against scratch is most of what is left:** 127 of Gemma's 181 mistakes on the full split, and 184
  of the CLIP probe's 291.
- **Fine-tuned Gemma's lead over Gemini is weaker than it looks.** On the 120 crops it is 0.058 (+0.008 to +0.111), but:
  - Gemma learned from 2,694 labelled CarDD crops and Gemini saw none, so this compares a trained model
    with an untrained one, not the two models as such.
  - The 120 crops flatter the fine-tuned model. A balanced sample measures recall averaged equally over
    the types, which is 0.934 on the full split, not 0.975. They did not flatter the CLIP probe (0.883 on
    the 120, 0.899 on the full split), and Gemini was run on the 120 only.
- **Copied photos do not explain the score.** A thumbnail comparison found a near-copy in the training
  split for 2 of the 810 validation photos, none among those behind the 120 crops. Leaving the 2 out does
  not change Gemma's full-split scores. The same car photographed from another angle would not be caught.

Limits: one training run of each, with one seed; nothing says how they do on photos from outside CarDD.
No training setting was tuned against these scores (the probe's regularisation is chosen inside the
training split). The untrained Mac model is compressed differently
from the server's `gemma4:e2b-it-qat` (0.667 below), so the two are not the same baseline.

### Zero-shot

3 December 2026. All seven models saw the same 120 validation crops: 20 of each type, from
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

Code is written and tested on a Mac. The zero-shot models run on a Linux server with the GPU; the Gemma
fine-tune runs on the Mac. On either:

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

**Dataset access confirmed; third-party use not.** The PIC Lab replied "You can access the dataset" to a
request to use the data with commercial model services and rented cloud servers. The reply as recorded
here mentions neither, so neither is treated as authorised.

## Models

### Ollama on the GPU server

Ollama is installed directly on the server (Gemma 4 needs version 0.30.5 or newer). Copy the code from the
Mac:

```bash
scp -r .gitignore .dockerignore .env.example README.md SCALING.md requirements*.txt pytest.ini *.py tests k8s <user>@<server>:/data/vlm/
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

### Fine-tuning Gemma on a Mac

Unsloth runs on Apple Silicon through MLX, in its own virtual environment (a Docker container on a Mac
cannot use the GPU). It needs `data/crops/` on the Mac. Python 3.13 was used.

```bash
brew install python@3.13 macmon
/opt/homebrew/bin/python3.13 -m venv .venv-mlx
.venv-mlx/bin/pip install unsloth pillow

caffeinate -is .venv-mlx/bin/python thermal_guard.py -- .venv-mlx/bin/python finetune_gemma_mlx.py train

predict() { .venv-mlx/bin/python finetune_gemma_mlx.py predict "$@"; }
adapter=outputs/gemma4-e2b-mlx-lora
predict --per-class 20                         # before training
predict --adapter $adapter --per-class 20      # fine-tuned, the 120 comparison crops
predict --adapter $adapter --out outputs/full-val__gemma4-e2b-mlx-lora.jsonl    # all of val
```

- **Model:** `unsloth/gemma-4-E2B-it-UD-MLX-4bit` (4-bit), downloaded into `.hf-cache/` on first use,
  about 4.6 GB.
- **Training:** LoRA of rank 16 on the attention and MLP layers of the image and language parts (30.7
  million trainable parameters), 1 epoch, 674 steps of 4 crops, learning rate 1e-4 with cosine decay.
- **Versions:** unsloth 2026.12.1, mlx 0.32.5, mlx-vlm 0.8.1, transformers 5.17.0, trl 1.15.0.
- **Cost on the M5 Pro:** about 62 minutes of training, 6.5 GB of MLX memory at peak, and about 16 GB of
  swap with other applications open.
- **Heat:** the GPU peaked at 93 °C and macOS stayed "nominal". `thermal_guard.py` logs temperatures to
  `outputs/thermal.csv` and pauses the run at "critical" or 105 °C; it never had to. Training also rests
  after each epoch until the Mac is down to 65 °C (at least 2 minutes, at most 10).
- **Keep the Mac plugged in, open and awake.** A run stops while it sleeps.
- **Checkpoints** are written every 100 steps, keeping the last two. `predict --adapter` can load one;
  the script does not resume training from them.

The adapter is trained on CarDD, so it stays in `outputs/` and is not committed. `finetune_gemma.py` is a
version for NVIDIA cards that has not been run on the server and has a known bug in loading the model.

### CLIP linear probe

A small classifier (logistic regression) on frozen CLIP image features, as a much cheaper rival that
learns from the same crops. Its regularisation strength is chosen by cross-validation within the training
split. On the server:

```bash
python clip_probe.py --per-class 20                       # same training crops as Gemma, 120 crops
python clip_probe.py --per-class 20 --train-per-class 0   # all 6,211 training crops, 120 crops
python clip_probe.py --out outputs/full-val__clip-linear-probe.jsonl      # all of val
```

## Tracking and scaling out

Set `MLFLOW_TRACKING_URI` and any of the scripts above records its run to MLflow, with traces. For
fine-tuning across several GPUs or machines there is `finetune_ray.py` (Ray), and `k8s/` runs it on a
Kubernetes cluster. These have been tried on a Mac with a tiny test model only, **not yet on GPUs or a
cluster**. See [SCALING.md](SCALING.md).

## Score

To keep track of the comparison, gather the predictions on the Mac, where `outputs/` is git-ignored, and
write the scores to `RESULTS.md`:

```bash
scp '<user>@<server>:/data/vlm/outputs/o*__val__plain__up896.jsonl' '<user>@<server>:/data/vlm/outputs/hf__*__val.jsonl' '<user>@<server>:/data/vlm/outputs/full-val__*.jsonl' outputs/
.venv/bin/python score.py outputs/o*__val__plain__up896.jsonl outputs/hf__*__val.jsonl --save RESULTS.md
```

The first pattern matches the Ollama and OpenRouter runs with the default prompt, and the second also
takes in the Mac runs and the CLIP probe on the 120 crops. `RESULTS.md` holds scores only, so it can be
committed. Full-split runs are scored on their own:
`.venv/bin/python score.py outputs/full-val__*.jsonl`.

`.venv/bin/python make_charts.py` redraws the two charts at the top from the same files (it also needs
`outputs/full-val__gemma4-e2b-mlx-lora.jsonl` for their footnote). Like `RESULTS.md`, they hold scores only.

Reports accuracy and macro F1 with 95% intervals (resampling whole photos), per-class results, a
confusion matrix and the always-guess-the-majority baseline.

Choose models and prompts on `val`. Keep `test` for the final comparison. `--per-class` gives a balanced
sample, so its scores are not comparable with full-split scores.

## Plan

1. Zero-shot comparison of seven models: done, above.
2. Fine-tune Gemma 4 E2B with Unsloth (LoRA): done on the Mac, above.
3. CLIP linear probe, as a cheaper rival: done, above.
4. Next: choose the models to keep and score them once on the test split.
5. Later: a fine-tuned CNN or ViT, SigLIP, and finding and classifying damage on whole photos (detection
   or segmentation).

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
