import pytest

import classify
import tracking

ROWS = [{"file": "val/1.jpg", "image_id": "1", "label": "dent"},
        {"file": "val/2.jpg", "image_id": "2", "label": "crack"}]


def test_without_a_server_address_nothing_is_recorded(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    with tracking.run("a", {"p": 1}) as run_id:
        tracking.log_metrics({"x": 1})
        with tracking.span("b") as done:
            done(y=2)
    tracking.flush()
    assert run_id is None


def test_writing_predictions_resumes_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    out = tmp_path / "p.jsonl"
    classify.run(ROWS[:1], out, lambda row: ("dent", "r"))
    asked = []
    classify.run(ROWS, out, lambda row: asked.append(row["file"]) or ("dent", "r"))
    assert asked == ["val/2.jpg"]
    assert [r["file"] for r in classify.read_records(out)] == ["val/1.jpg", "val/2.jpg"]


def test_other_processes_get_the_address_but_no_credentials(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://server:5000")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "secret")
    monkeypatch.setenv("HF_TOKEN", "secret")
    env = tracking.worker_env()
    assert env["MLFLOW_TRACKING_URI"] == "http://server:5000"
    assert "secret" not in env.values()
    assert env["MLFLOW_DISABLE_TELEMETRY"] == "true"


def test_a_prediction_run_records_scores_the_file_and_one_trace_a_crop(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    pytest.importorskip("sqlalchemy")  # the small client (mlflow-skinny) cannot open a database itself
    monkeypatch.chdir(tmp_path)  # a database address puts the recorded files under the current folder
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path}/mlflow.db")
    classify.run(ROWS, tmp_path / "p.jsonl", lambda row: ("dent", "r"), info={"model": "m"})
    tracking.flush()

    experiment = mlflow.get_experiment_by_name(tracking.EXPERIMENT).experiment_id
    client = mlflow.MlflowClient()
    [run] = client.search_runs([experiment])
    assert run.data.params["model"] == "m"
    assert run.data.metrics["accuracy"] == 0.5
    assert [a.path for a in client.list_artifacts(run.info.run_id)] == ["p.jsonl"]
    traces = mlflow.search_traces(locations=[experiment], return_type="list")
    assert sorted(t.data.spans[0].inputs["file"] for t in traces) == ["val/1.jpg", "val/2.jpg"]
    assert {t.info.trace_metadata["mlflow.sourceRun"] for t in traces} == {run.info.run_id}
