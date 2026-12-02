"""MLflow mirroring (optional) and the Evidently drift report (optional).

Tests that need mlflow or evidently are skipped when the package is not
installed (pip install -r requirements-tracking.txt).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from src.models.tracking import log_model_version, mlflow_settings, resolve_tracking_uri
from src.models.train import run_training


def test_tracking_is_off_in_test_config(config):
    assert mlflow_settings(config) is None
    assert log_model_version(None, {}, config, promoted=True) is None


def test_relative_sqlite_uri_is_anchored_at_project_root():
    import tempfile
    from pathlib import Path

    from src.config import PROJECT_ROOT

    resolved = resolve_tracking_uri("sqlite:///mlflow.db")
    assert resolved == "sqlite:///" + (PROJECT_ROOT / "mlflow.db").as_posix()

    # Absolute paths are left alone, whatever the operating system.
    absolute = (Path(tempfile.gettempdir()) / "mlflow.db").resolve().as_posix()
    assert resolve_tracking_uri(f"sqlite:///{absolute}") == f"sqlite:///{absolute}"
    assert resolve_tracking_uri("sqlite:////abs/path.db") == "sqlite:////abs/path.db"
    assert resolve_tracking_uri("http://localhost:5000") == "http://localhost:5000"


def test_missing_mlflow_never_breaks_training(config, sample_df, tmp_path, monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "mlflow" or name.startswith("mlflow."):
            raise ImportError("simulated")
        return real_import(name, *args, **kwargs)

    cfg = copy.deepcopy(config)
    cfg["paths"]["models_dir"] = str(tmp_path / "models")
    cfg["tracking"]["mlflow"].update({"enabled": True, "tracking_uri": "sqlite:///unused.db"})
    monkeypatch.setattr(builtins, "__import__", fake_import)
    result = run_training(cfg, df=sample_df)
    assert result["mlflow"] is None
    assert (tmp_path / "models" / result["version"] / "model.joblib").is_file()


def test_versions_are_mirrored_and_promotion_follows(config, sample_df, tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    from src.models.registry import promote_version
    from src.models.tracking import promote_in_mlflow

    cfg = copy.deepcopy(config)
    cfg["paths"]["models_dir"] = str(tmp_path / "models")
    db = (tmp_path / "mlflow.db").as_posix()
    cfg["tracking"]["mlflow"].update({
        "enabled": True,
        "tracking_uri": f"sqlite:///{db}",
        "artifact_location": str(tmp_path / "mlruns"),
        "experiment_name": "test-experiment",
        "registered_model_name": "test-model",
    })

    first = run_training(cfg, df=sample_df)
    second = run_training(cfg, df=sample_df)
    assert first["mlflow"]["registered_version"] == "1"
    assert second["mlflow"]["registered_version"] == "2"

    client = mlflow.tracking.MlflowClient(tracking_uri=f"sqlite:///{db}")
    assert str(client.get_model_version_by_alias("test-model", "production").version) == "2"

    # Roll back in both registries.
    promote_version(cfg["paths"]["models_dir"], first["version"])
    assert promote_in_mlflow(cfg, first["version"])
    assert str(client.get_model_version_by_alias("test-model", "production").version) == "1"

    mlflow.set_tracking_uri(f"sqlite:///{db}")
    loaded = mlflow.sklearn.load_model("models:/test-model@production")
    X = sample_df[cfg["features"]["required_inputs"]].head(20)
    run = client.get_run(first["mlflow"]["run_id"])
    assert run.data.tags["model_version"] == first["version"]
    assert "test_auprc" in run.data.metrics
    np.testing.assert_allclose(loaded.predict_proba(X), first_pipeline_proba(first, X))


def first_pipeline_proba(result, X):
    from src.models.registry import load_model_version

    pipeline, _, _ = load_model_version(result["model_dir"].parent, result["version"])
    return pipeline.predict_proba(X)


def test_evidently_report_flags_shifted_amounts(sample_df, tmp_path):
    pytest.importorskip("evidently")
    from src.monitoring.evidently_report import build_drift_report, prepare_frame

    reference = sample_df[sample_df["step"] <= 400]
    current = sample_df[sample_df["step"] > 400].assign(amount=lambda d: d["amount"] * 20)
    summary = build_drift_report(
        prepare_frame(reference), prepare_frame(current), tmp_path / "drift.html"
    )
    assert (tmp_path / "drift.html").stat().st_size > 10_000
    assert summary.get("drifted_columns", 1) >= 1


def test_prepare_frame_has_no_identifiers_or_clock(sample_df):
    from src.monitoring.evidently_report import prepare_frame

    frame = prepare_frame(sample_df.head(10), scores=np.zeros(10))
    assert "nameOrig" not in frame.columns and "step" not in frame.columns
    assert {"hour_of_day", "fraud_score"} <= set(frame.columns)
