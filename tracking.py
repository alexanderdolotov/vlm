"""Experiment tracking and tracing with MLflow, on only when MLFLOW_TRACKING_URI is set.

Without that variable every function here does nothing, so the other scripts need neither MLflow nor a
server. What is recorded: settings, scores, training loss, per-crop predictions (file name, true label,
reply), timings, and the trained adapter. Never an image. The labels and the adapter come from CarDD,
so point it only at a server you control.

Importing this module also turns off usage statistics in MLflow, Ray and Hugging Face.
"""
import contextlib
import os
from pathlib import Path

EXPERIMENT = "cardd-damage-type"
# no usage statistics unless asked for; set before the libraries are imported
QUIET = {"MLFLOW_DISABLE_TELEMETRY": "true", "RAY_USAGE_STATS_ENABLED": "0", "HF_HUB_DISABLE_TELEMETRY": "1"}
for _name, _value in QUIET.items():
    os.environ.setdefault(_name, _value)


def enabled():
    return bool(os.environ.get("MLFLOW_TRACKING_URI"))


def _mlflow():
    try:
        import mlflow
    except ImportError as error:
        raise SystemExit("MLFLOW_TRACKING_URI is set but MLflow is not installed: "
                         "pip install -r requirements-tracking.txt, or unset the variable") from error
    return mlflow


def worker_env():
    """The settings another process needs to record to the same place. No passwords or tokens."""
    names = ["MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME", *QUIET]
    return {name: os.environ[name] for name in names if name in os.environ}


def connect():
    """Point MLflow at this project's experiment; needed once in each process that records."""
    if enabled():
        _mlflow().set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", EXPERIMENT))


@contextlib.contextmanager
def run(name, params=None, tags=None):
    """An MLflow run around the block; yields its id, or None when tracking is off."""
    if not enabled():
        yield None
        return
    mlflow = _mlflow()
    connect()
    with mlflow.start_run(run_name=name, tags=tags, nested=mlflow.active_run() is not None) as active:
        if params:
            mlflow.log_params(params)
        yield active.info.run_id


def active_run_id():
    active = _mlflow().active_run() if enabled() else None
    return active.info.run_id if active else None


def log_metrics(metrics, step=None, run_id=None):
    """The numbers in `metrics`, on the active run or on `run_id`, which may belong to another process."""
    run_id = run_id or active_run_id()
    numbers = {name: value for name, value in metrics.items() if isinstance(value, (int, float))}
    if enabled() and run_id and numbers:
        _mlflow().log_metrics(numbers, step=step, run_id=run_id)


def log_artifact(path, folder=None):
    if active_run_id():
        _mlflow().log_artifact(str(path), artifact_path=folder)


def log_adapter(folder):
    """The adapter's files, without the training checkpoints that may sit beside them."""
    if active_run_id():
        for path in sorted(Path(folder).iterdir()):
            if path.is_file():
                log_artifact(path, "adapter")


@contextlib.contextmanager
def span(name, inputs=None, attributes=None, run_id=None):
    """A trace span around the block; yields a function that records what came out.

    Only what is passed in is recorded: never pass images.
    """
    if not enabled():
        yield lambda **outputs: None
        return
    with _mlflow().start_span(name, attributes=attributes, run_id=run_id) as current:
        if inputs:
            current.set_inputs(inputs)
        yield lambda **outputs: current.set_outputs(outputs)


def flush():
    """Wait until traces are written; call before a worker process is stopped."""
    if enabled():
        _mlflow().flush_trace_async_logging()


def trainer_callback(run_id=None):
    """A Trainer callback that records the loss and learning rate at each logging step."""
    from transformers import TrainerCallback

    class LogToMLflow(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero:
                return
            try:
                log_metrics(logs or {}, step=state.global_step, run_id=run_id)
            except Exception as error:  # an unreachable server must not end hours of training
                print(f"[tracking] step {state.global_step} not recorded: {error}", flush=True)

    return LogToMLflow()
