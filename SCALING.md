# Tracking, tracing and scaling out

Three optional layers on top of the scripts in the [README](README.md):

- **MLflow** records runs and traces from any of the scripts.
- **Ray** (`finetune_ray.py`) fine-tunes and predicts with several GPUs, on one machine or many.
- **Kubernetes** (`k8s/`) runs that as a job on a cluster, with its own MLflow server.

Without `MLFLOW_TRACKING_URI` set, the existing scripts need neither MLflow nor Ray.

## What has been run, and what has not

Run, on the Mac (3 December 2026):

- `finetune_ray.py` train and predict with two CPU workers, a tiny random Gemma 4 test model and plain
  coloured squares in place of crops.
- Killing a worker during training: Ray restarted both, and training continued from the last complete
  checkpoint. Running a finished job again trained nothing and left the adapter as it was.
- Two identical runs gave identical adapters.
- MLflow recording from the Ray scripts and, in a two-step run, from the MLX fine-tune.
- With the real Gemma 4 E2B configuration and processor (no weights): the layer selection and the batching.
- The Kubernetes manifests against the Kubernetes 1.33 and KubeRay 1.8.0 schemas, and the MLflow server's
  host setting on a local server.

**Not run:** Ray on a GPU, real Gemma 4 weights through Ray, 4-bit loading, more than one machine, the
container build, and any Kubernetes cluster. Expect to fix things on the first real deployment.
`finetune_gemma.py` (the NVIDIA Unsloth version) records to MLflow too, but still has its loading bug.

## MLflow

The client goes into whichever venv runs the script; `requirements-ray.txt` already includes the server.

```bash
.venv-mlx/bin/pip install -r requirements-tracking.txt      # for example
```

Start a server (here from the Ray venv, keeping its files in the git-ignored `outputs/`) and point the
scripts at it. Port 5000 is taken by macOS.

```bash
.venv-ray/bin/mlflow server --host 127.0.0.1 --port 5055 \
  --backend-store-uri sqlite:///outputs/mlflow.db --artifacts-destination outputs/mlartifacts
# in another terminal
export MLFLOW_TRACKING_URI=http://127.0.0.1:5055
.venv-ray/bin/python score.py outputs/o*__val__plain__up896.jsonl outputs/hf__*__val.jsonl   # import past results
```

Runs go to the experiment `cardd-damage-type` (change it with `MLFLOW_EXPERIMENT_NAME`).

| Command | Run kind | Recorded | Traces |
|---|---|---|---|
| `classify.py`, `classify_hf.py`, `clip_probe.py`, any `predict` | predict | settings, scores, the predictions file | one per crop |
| any `train` | train | settings, loss at each logging step, the adapter | the training phases |
| `score.py` | score | scores with intervals, the predictions file | none |

- **Never images.** Traces hold the crop's file name, the reply and the time taken.
- **Keep the server private.** The per-crop labels and the adapters come from CarDD.
- Usage statistics of MLflow, Ray and Hugging Face are turned off by `tracking.py`.

## Ray

Python 3.13 was used. The smoke test needs no dataset and takes under a minute after a 60 MB download.

```bash
python3.13 -m venv .venv-ray
.venv-ray/bin/pip install -r requirements-ray.txt pytest
RAY_SMOKE=1 .venv-ray/bin/pytest tests/test_ray_smoke.py
```

On a Linux machine with NVIDIA GPUs:

```bash
python finetune_ray.py train --num-workers 2          # one worker per GPU
python finetune_ray.py predict --num-workers 2 --adapter outputs/ray-lora
python score.py outputs/hf__ray-lora__val.jsonl
```

- `--model-id` picks the model (default `google/gemma-4-E2B-it`, 10 GB of weights).
- `--load-in-4bit` loads 4-bit weights. The 8 GB server card is unlikely to be enough for Gemma 4 E2B
  even so, because of the large table described in `finetune_gemma.py`.
- `--per-class 0` trains on all 6,211 crops; the default is up to 500 of each type.
- `--run-name` with an earlier run's name continues it. Checkpoints go to `--storage-path`.

**Comparing with the Mac fine-tune:** the question, answer, crops and training settings are the same.
The weights are not (16-bit here, 4-bit MLX there), and Ray adapts one more layer
(`per_layer_model_projection`). One optimizer step takes `batch-size × grad-accum × num-workers` crops, so
more workers mean fewer, larger steps: with 2 workers an epoch has half as many, and the learning rate may
need to change. A Ray result is a new experiment, not a rerun of the 0.975 one.

**What more GPUs do:** they train and predict faster. Each holds a whole copy of the model, so they do
**not** make room for a model that does not fit on one.

## Kubernetes

You need a cluster with NVIDIA GPU nodes, a storage class that supports `ReadWriteMany` (such as NFS), a
container registry and the KubeRay operator:

```bash
helm repo add kuberay https://ray-project.github.io/kuberay-helm/
helm install kuberay-operator kuberay/kuberay-operator --version 1.8.0
```

**Licence first.** A cloud provider's cluster, storage or registry is a third party. Do not copy CarDD,
or an adapter trained on it, there without the PIC Lab's authorisation.

1. Build and push the image. It holds code and libraries only (`.dockerignore` lets nothing else in).

   ```bash
   docker build --platform linux/amd64 -f k8s/Dockerfile -t <registry>/cardd-ray:0.1 .
   docker push <registry>/cardd-ray:0.1
   ```

2. Set the storage class in `k8s/storage.yaml`, then start storage and MLflow: `kubectl apply -k k8s`
3. Copy the crops onto the shared volume, using the commands at the top of `k8s/loader.yaml`.
4. In `k8s/rayjob.yaml`, set `<registry>`, the number of GPU workers (`replicas` and `NUM_WORKERS`) and
   what your GPU nodes require, then start the job: `kubectl create -f k8s/rayjob.yaml`
5. Follow it:

   ```bash
   kubectl get rayjob cardd-finetune
   kubectl logs -f job/cardd-finetune
   kubectl port-forward svc/mlflow 5055:5000        # then open http://localhost:5055
   ```

The job trains, predicts on the validation split and scores (`k8s/pipeline.sh`). The adapter and
predictions stay on the shared volume under `adapters/` and `outputs/`. To run it again, delete the old
RayJob first; the same `RUN_NAME` continues or reuses the run, a new one starts over.

Neither the MLflow server nor Ray's dashboard has a login. Do not expose them outside the cluster. The
MLflow database is a SQLite file, which suits one team and a few jobs at a time.

## Extending

| To | Change |
|---|---|
| Try another model | `--model-id`, and `--target-modules` if its layers are named differently. The script stops if the model's chat template cannot be handled. |
| Fit a model too big for one GPU | Split it with FSDP or DeepSpeed in `train_loop`'s `TrainingArguments`. Not included: a first try at FSDP split nothing on CPU, so it needs GPUs to build and check. |
| Use another task or dataset | `LABELS` and the question (`prepare_crops.py`, `classify.py`), and the crops manifest. |
| Search settings | Ray Tune around the `TorchTrainer` in `finetune_ray.py`. |
| Outgrow a shared folder | `s3://...` for `--storage-path`; Ray Data for the crops (the trainer is already wrapped with Ray's `prepare_trainer`). |
| Record something new | `tracking.run`, `tracking.log_metrics` and `tracking.span`. |
