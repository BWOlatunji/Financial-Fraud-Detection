"""Model training.

This module is used only when a model is being built. Nothing here is
imported by the prediction path (``src.inference``) or the API: serving a
transaction never requires the training data or a retrain.

Documented training procedure (``run_training``):

1. Load and validate the historical data.
2. Split chronologically into train / validation / test.
3. Fit the pipeline on train; early-stop XGBoost on validation AUPRC.
4. Choose the decision threshold on validation (strategy from config).
5. Compute validation and test metrics from the actual predictions.
6. Build the drift reference profile from the training inputs.
7. Save pipeline + threshold + metadata as a new model version.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import numeric_features, resolve_path
from src.data.loader import file_sha256, load_raw_data
from src.data.split import chronological_split, split_summary
from src.models.evaluate import (
    business_cost,
    compute_metrics,
    select_threshold,
    threshold_table,
)
from src.models.pipeline import build_pipeline, positive_class_weight
from src.models.registry import save_model_version
from src.models.tracking import log_model_version
from src.monitoring.drift import build_reference_profile

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    """A fitted pipeline plus the facts needed to describe how it was fitted."""

    pipeline: Pipeline
    model_type: str
    class_weighting: str
    pos_weight: float
    best_iteration: int | None
    feature_set: str
    model_features: list[str]


def with_overrides(
    config: dict[str, Any],
    *,
    feature_set: str | None = None,
) -> dict[str, Any]:
    """Return a deep copy of the config with selected settings replaced."""
    new_config = copy.deepcopy(config)
    if feature_set is not None:
        if feature_set not in new_config["features"]["sets"]:
            raise ValueError(f"Unknown feature set: {feature_set!r}")
        new_config["features"]["active_set"] = feature_set
    return new_config


def train_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame | None,
    config: dict[str, Any],
    *,
    model_type: str | None = None,
    class_weighting: str | None = None,
    feature_set: str | None = None,
) -> TrainedModel:
    """Fit one pipeline.

    Args:
        train_df: Training rows (required input columns + target).
        val_df: Later rows used only for XGBoost early stopping. If None,
            XGBoost trains for the full ``n_estimators``.
        config: Project configuration.
        model_type / class_weighting / feature_set: Optional overrides of the
            config, used for baselines and comparisons.
    """
    config = with_overrides(config, feature_set=feature_set)
    model_type = model_type or config["model"]["type"]
    class_weighting = class_weighting or config["model"]["class_weighting"]

    inputs = list(config["features"]["required_inputs"])
    target = config["data"]["target"]

    X_train, y_train = train_df[inputs], train_df[target].astype(int)
    n_positive = int(y_train.sum())
    n_negative = int(len(y_train) - n_positive)
    pos_weight = positive_class_weight(n_negative, n_positive, class_weighting)

    use_early_stopping = model_type == "xgboost" and val_df is not None and len(val_df) > 0
    pipeline = build_pipeline(
        config, pos_weight, model_type=model_type, early_stopping=use_early_stopping
    )

    logger.info(
        "Training %s | features=%s | weighting=%s (pos_weight=%.2f) | rows=%d | fraud=%d",
        model_type, config["features"]["active_set"], class_weighting, pos_weight,
        len(X_train), n_positive,
    )

    if use_early_stopping:
        # XGBoost needs the validation set already transformed. Fit the
        # transformer steps on TRAINING data only, then transform validation.
        transformer = pipeline[:-1]
        transformer.fit(X_train, y_train)
        X_val_transformed = transformer.transform(val_df[inputs])
        y_val = val_df[target].astype(int)
        pipeline.fit(
            X_train, y_train,
            classifier__eval_set=[(X_val_transformed, y_val)],
            classifier__verbose=False,
        )
    else:
        pipeline.fit(X_train, y_train)

    best_iteration = getattr(pipeline.named_steps["classifier"], "best_iteration", None)
    if best_iteration is not None:
        best_iteration = int(best_iteration)
        logger.info("Early stopping selected iteration %d", best_iteration)

    return TrainedModel(
        pipeline=pipeline,
        model_type=model_type,
        class_weighting=class_weighting,
        pos_weight=float(pos_weight),
        best_iteration=best_iteration,
        feature_set=config["features"]["active_set"],
        model_features=list(
            pipeline.named_steps["preprocessor"].get_feature_names_out()
        ),
    )


def predict_scores(pipeline: Pipeline, df: pd.DataFrame, config: dict[str, Any]):
    """Fraud probabilities for the rows of ``df``."""
    return pipeline.predict_proba(df[list(config["features"]["required_inputs"])])[:, 1]


def run_training(
    config: dict[str, Any],
    data_path: str | Path | None = None,
    *,
    promote: bool = True,
    df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Train, evaluate and register a new model version.

    Args:
        config: Project configuration.
        data_path: Override for ``data.raw_path``.
        promote: Mark the new version as the production model.
        df: Already-loaded data (tests / notebook). If given, ``data_path``
            is used only for the dataset record.

    Returns:
        {"version", "model_dir", "metadata", "threshold_table"}
    """
    target = config["data"]["target"]
    inputs = list(config["features"]["required_inputs"])

    dataset_record: dict[str, Any] = {"source": "in-memory DataFrame"}
    if df is None:
        path = resolve_path(data_path or config["data"]["raw_path"])
        df = load_raw_data(path)
        dataset_record = {
            "source": "https://www.kaggle.com/datasets/ealaxi/paysim1",
            "file_name": path.name,
            "sha256": file_sha256(path),
        }
    dataset_record.update({"rows": int(len(df)), "fraud_cases": int(df[target].sum())})

    train_df, val_df, test_df = chronological_split(
        df,
        config["split"]["train_end_step"],
        config["split"]["val_end_step"],
        config["data"]["time_column"],
    )
    for name, part in (("training", train_df), ("validation", val_df), ("test", test_df)):
        if len(part) == 0 or part[target].sum() == 0:
            raise ValueError(
                f"The {name} split has no rows or no fraud cases; check split settings."
            )

    summary = split_summary({"train": train_df, "validation": val_df, "test": test_df}, target)
    logger.info("Chronological split:\n%s", summary.to_string())

    trained = train_model(train_df, val_df, config)
    return evaluate_and_register(
        trained, train_df, val_df, test_df, config, dataset_record, promote=promote
    )


def evaluate_and_register(
    trained: TrainedModel,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: dict[str, Any],
    dataset_record: dict[str, Any],
    *,
    promote: bool = True,
) -> dict[str, Any]:
    """Steps 4-7 of the training procedure for an already-fitted model.

    Selects the threshold on validation, computes every metric from the
    model's actual predictions, and saves the result as a new version. The
    metadata is assembled here and nowhere else, so the numbers stored with
    a model always describe that model.

    Returns:
        {"version", "model_dir", "metadata", "threshold_table"}
    """
    target = config["data"]["target"]
    inputs = list(config["features"]["required_inputs"])
    summary = split_summary({"train": train_df, "validation": val_df, "test": test_df}, target)

    val_prob = predict_scores(trained.pipeline, val_df, config)
    test_prob = predict_scores(trained.pipeline, test_df, config)

    threshold, threshold_info = select_threshold(
        val_df[target], val_prob, val_df["amount"], config
    )
    logger.info("Selected decision threshold %.6f (%s)", threshold, threshold_info["strategy"])

    costs = config["business_costs"]
    metrics = {
        "validation": compute_metrics(val_df[target], val_prob, threshold, val_df["amount"]),
        "test": compute_metrics(test_df[target], test_prob, threshold, test_df["amount"]),
    }
    cost_summary = {
        "assumptions": dict(costs),
        "validation": business_cost(
            val_df[target], val_prob >= threshold, val_df["amount"], costs
        ),
        "test": business_cost(
            test_df[target], test_prob >= threshold, test_df["amount"], costs
        ),
    }
    table = threshold_table(test_df[target], test_prob, test_df["amount"], costs)

    reference = build_reference_profile(
        train_df[inputs],
        numeric=[c for c in inputs if c not in config["features"]["categorical"]],
        categorical=list(config["features"]["categorical"]),
        n_bins=int(config["monitoring"]["psi_bins"]),
    )

    metadata = {
        "model_type": trained.model_type,
        "feature_set": trained.feature_set,
        "required_inputs": inputs,
        "numeric_features": numeric_features(
            with_overrides(config, feature_set=trained.feature_set)
        ),
        "model_features": trained.model_features,
        "allowed_types": list(config["features"]["allowed_types"]),
        "class_weighting": trained.class_weighting,
        "scale_pos_weight": trained.pos_weight,
        "best_iteration": trained.best_iteration,
        "threshold": threshold,
        "threshold_selection": threshold_info,
        "metrics": metrics,
        "business_cost": cost_summary,
        "split": {
            **{k: int(v) for k, v in config["split"].items()},
            "summary": summary.reset_index().to_dict(orient="records"),
        },
        "dataset": dataset_record,
        "random_seed": int(config["project"]["random_seed"]),
        "config_snapshot": copy.deepcopy(config),
        "reference_profile": reference,
    }

    version, model_dir, metadata = save_model_version(
        trained.pipeline,
        threshold,
        metadata,
        models_dir=resolve_path(config["paths"]["models_dir"]),
        promote=promote,
    )

    mlflow_info = log_model_version(trained.pipeline, metadata, config, promoted=promote)

    logger.info(
        "Registered model %s | test AUPRC=%.4f precision=%.4f recall=%.4f value recall=%.4f",
        version, metrics["test"]["auprc"], metrics["test"]["precision"],
        metrics["test"]["recall"], metrics["test"]["value_recall"],
    )
    return {
        "version": version,
        "model_dir": model_dir,
        "metadata": metadata,
        "threshold_table": table,
        "mlflow": mlflow_info,
    }
