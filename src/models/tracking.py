"""Optional MLflow tracking and model registry.

The project's own registry (``src/models/registry.py``) stays the source of
truth: the API loads from ``models/`` and needs nothing else. This module
mirrors every saved version into MLflow so runs can be browsed, compared and
promoted with MLflow's tools:

* one MLflow run per model version, with parameters, validation and test
  metrics, the full ``metadata.json`` and the fitted pipeline;
* the pipeline registered as a new version of ``registered_model_name``;
* the alias ``production`` moved to it when it is promoted locally.

Tracking must never break training. If MLflow is not installed, is disabled
in the config, or fails, a warning is logged and training carries on.

Browse runs::

    mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.config import resolve_path

logger = logging.getLogger(__name__)

PRODUCTION_ALIAS = "production"
_METRIC_KEYS = (
    "auprc", "roc_auc", "precision", "recall", "f1", "value_recall",
    "false_positive_rate", "alerts", "false_positives", "false_negatives",
)


def mlflow_settings(config: dict[str, Any]) -> dict[str, Any] | None:
    """The ``tracking.mlflow`` block if tracking is enabled, else None."""
    settings = (config.get("tracking") or {}).get("mlflow") or {}
    return settings if settings.get("enabled") else None


def resolve_tracking_uri(uri: str) -> str:
    """Anchor a relative ``sqlite:///file.db`` URI at the project root."""
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        path = Path(uri[len(prefix):])
        # Relative only when the path has neither a drive nor a root
        # ("mlflow.db"). "/abs/x.db" and "C:/x.db" are left as written on
        # every OS; on Windows "/abs/x.db" is rooted but not "absolute".
        if not path.anchor:
            return prefix + resolve_path(path).as_posix()
    return uri


def _flat_params(metadata: dict[str, Any]) -> dict[str, Any]:
    config = metadata.get("config_snapshot", {})
    params = {f"xgb_{k}": v for k, v in config.get("model", {}).get("params", {}).items()}
    params.update({
        "model_type": metadata.get("model_type"),
        "feature_set": metadata.get("feature_set"),
        "class_weighting": metadata.get("class_weighting"),
        "scale_pos_weight": round(float(metadata.get("scale_pos_weight", 0.0)), 4),
        "best_iteration": metadata.get("best_iteration"),
        "early_stopping_rounds": config.get("model", {}).get("early_stopping_rounds"),
        "threshold_strategy": metadata.get("threshold_selection", {}).get("strategy"),
        "decision_threshold": metadata.get("threshold"),
        "random_seed": metadata.get("random_seed"),
        "train_end_step": metadata.get("split", {}).get("train_end_step"),
        "val_end_step": metadata.get("split", {}).get("val_end_step"),
        "dataset_sha256": (metadata.get("dataset", {}).get("sha256") or "")[:16],
    })
    return {k: v for k, v in params.items() if v is not None}


def _log_model(mlflow, pipeline, registered_name: str):
    """Log and register the pipeline.

    MLflow 3 saves scikit-learn models with skops, which (unlike pickle) only
    loads object types it is told to trust. We trust exactly the types in our
    own pipeline. If skops cannot serialise it, fall back to cloudpickle, and
    finally to the MLflow 2 call style (``artifact_path``).
    """
    attempts = []
    try:
        import skops.io as sio

        trusted = sio.get_untrusted_types(data=sio.dumps(pipeline))
        attempts.append({"serialization_format": "skops", "skops_trusted_types": trusted})
    except Exception as exc:  # skops missing or cannot handle an object
        logger.info("skops serialisation unavailable (%s); using cloudpickle.", type(exc).__name__)
    attempts.append({"serialization_format": "cloudpickle"})
    attempts.append({})

    last_error: Exception | None = None
    for extra in attempts:
        for location in ({"name": "model"}, {"artifact_path": "model"}):
            try:
                info = mlflow.sklearn.log_model(
                    pipeline, registered_model_name=registered_name, **location, **extra
                )
                logger.info("Model logged to MLflow with %s serialisation.",
                            extra.get("serialization_format", "default"))
                return info
            except TypeError as exc:  # argument not supported by this MLflow version
                last_error = exc
            except Exception as exc:
                last_error = exc
                break  # try the next serialisation format
    raise last_error  # type: ignore[misc]


def log_model_version(
    pipeline,
    metadata: dict[str, Any],
    config: dict[str, Any],
    *,
    promoted: bool,
) -> dict[str, Any] | None:
    """Mirror one saved model version into MLflow.

    Returns:
        ``{"run_id", "registered_model", "registered_version"}`` or None if
        tracking is disabled or failed (a warning is logged; never raises).
    """
    settings = mlflow_settings(config)
    if settings is None:
        return None

    try:
        import mlflow
        from mlflow.tracking import MlflowClient
    except ImportError:
        logger.warning(
            "MLflow tracking is enabled in the config but mlflow is not installed; "
            "skipping. Install it with: pip install -r requirements-tracking.txt"
        )
        return None

    try:
        mlflow.set_tracking_uri(resolve_tracking_uri(settings["tracking_uri"]))
        client = MlflowClient()
        name = settings["experiment_name"]
        experiment = client.get_experiment_by_name(name)
        if experiment is None:
            artifact_dir = resolve_path(settings.get("artifact_location", "mlruns"))
            artifact_dir.mkdir(parents=True, exist_ok=True)
            experiment_id = client.create_experiment(name, artifact_location=artifact_dir.as_uri())
        else:
            experiment_id = experiment.experiment_id

        version = metadata["model_version"]
        registered_name = settings["registered_model_name"]

        with mlflow.start_run(experiment_id=experiment_id, run_name=version) as run:
            mlflow.set_tags({
                "model_version": version,
                "feature_set": str(metadata.get("feature_set")),
                "promoted": str(promoted),
                "artifact_sha256": str(metadata.get("artifact_sha256", ""))[:16],
            })
            mlflow.log_params(_flat_params(metadata))
            for split in ("validation", "test"):
                values = metadata.get("metrics", {}).get(split, {})
                mlflow.log_metrics({
                    f"{split}_{key}": float(values[key])
                    for key in _METRIC_KEYS
                    if values.get(key) is not None
                })
            lean = {k: v for k, v in metadata.items() if k != "reference_profile"}
            mlflow.log_dict(lean, "metadata.json")
            info = _log_model(mlflow, pipeline, registered_name)

        registered_version = getattr(info, "registered_model_version", None)
        if registered_version is None:
            versions = client.search_model_versions(f"run_id = '{run.info.run_id}'")
            registered_version = versions[0].version if versions else None

        if registered_version is not None:
            # The tag links the MLflow version back to models/<version>.
            client.set_model_version_tag(registered_name, registered_version, "model_version", version)
            if promoted:
                client.set_registered_model_alias(
                    registered_name, PRODUCTION_ALIAS, registered_version
                )

        logger.info(
            "Logged model %s to MLflow (run %s, %s version %s%s)",
            version, run.info.run_id, registered_name, registered_version,
            ", alias production" if promoted else "",
        )
        return {
            "run_id": run.info.run_id,
            "registered_model": registered_name,
            "registered_version": None if registered_version is None else str(registered_version),
        }
    except Exception as exc:  # tracking must never break training
        logger.warning("MLflow tracking failed (%s: %s); the model is still saved in models/.",
                       type(exc).__name__, exc)
        return None


def promote_in_mlflow(config: dict[str, Any], model_version: str) -> bool:
    """Move the MLflow ``production`` alias to the version tagged ``model_version``.

    Called when a version is promoted or rolled back with
    ``scripts/manage_models.py``, so both registries agree. Returns True on
    success; logs a warning and returns False otherwise.
    """
    settings = mlflow_settings(config)
    if settings is None:
        return False
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(resolve_tracking_uri(settings["tracking_uri"]))
        client = MlflowClient()
        name = settings["registered_model_name"]
        matches = client.search_model_versions(
            f"name = '{name}' and tags.model_version = '{model_version}'"
        )
        if not matches:
            logger.warning("No MLflow version is tagged %s; alias not moved.", model_version)
            return False
        client.set_registered_model_alias(name, PRODUCTION_ALIAS, matches[0].version)
        logger.info("MLflow alias production -> %s version %s", name, matches[0].version)
        return True
    except Exception as exc:
        logger.warning("Could not update the MLflow alias (%s: %s).", type(exc).__name__, exc)
        return False
