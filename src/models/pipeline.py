"""Build the end-to-end model pipeline: features -> preprocessing -> classifier."""

from __future__ import annotations

import math
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.exceptions import ConfigError
from src.features.preprocessing import build_feature_step, build_preprocessor

MODEL_TYPES = ("xgboost", "logistic_regression", "decision_tree")
WEIGHTING_SCHEMES = ("none", "sqrt", "balanced")


def positive_class_weight(n_negative: int, n_positive: int, scheme: str) -> float:
    """Weight applied to fraud rows during training.

    * ``none``     -> 1 (no correction)
    * ``sqrt``     -> sqrt(n_negative / n_positive), a milder correction
    * ``balanced`` -> n_negative / n_positive (XGBoost's usual recommendation)
    """
    if scheme not in WEIGHTING_SCHEMES:
        raise ConfigError(f"Unknown class_weighting {scheme!r}; use one of {WEIGHTING_SCHEMES}")
    if n_positive == 0:
        raise ValueError("Training data contains no fraud cases.")
    ratio = n_negative / n_positive
    if scheme == "none":
        return 1.0
    if scheme == "sqrt":
        return math.sqrt(ratio)
    return ratio


def build_classifier(
    config: dict[str, Any],
    model_type: str,
    pos_weight: float,
    *,
    n_estimators: int | None = None,
    early_stopping: bool = True,
):
    """Create an unfitted classifier of the requested type."""
    seed = int(config["project"]["random_seed"])

    if model_type == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "xgboost is required for model.type=xgboost. "
                "Install the project requirements: pip install -r requirements.txt"
            ) from exc

        params = dict(config["model"]["params"])
        if n_estimators is not None:
            params["n_estimators"] = int(n_estimators)
        if early_stopping:
            params["early_stopping_rounds"] = int(config["model"]["early_stopping_rounds"])
        return XGBClassifier(scale_pos_weight=pos_weight, random_state=seed, **params)

    class_weight = None if pos_weight == 1.0 else {0: 1.0, 1: pos_weight}

    if model_type == "logistic_regression":
        return LogisticRegression(max_iter=1000, class_weight=class_weight, random_state=seed)

    if model_type == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=50, class_weight=class_weight, random_state=seed
        )

    raise ConfigError(f"Unknown model type {model_type!r}; use one of {MODEL_TYPES}")


def build_pipeline(
    config: dict[str, Any],
    pos_weight: float = 1.0,
    *,
    model_type: str | None = None,
    n_estimators: int | None = None,
    early_stopping: bool = True,
) -> Pipeline:
    """Assemble the full, unfitted pipeline.

    The pipeline accepts a raw DataFrame with the five required input
    columns and outputs fraud probabilities, so the exact same object is
    used in training, evaluation and serving.
    """
    model_type = model_type or config["model"]["type"]
    return Pipeline([
        ("features", build_feature_step()),
        (
            "preprocessor",
            build_preprocessor(config, scale_numeric=(model_type == "logistic_regression")),
        ),
        (
            "classifier",
            build_classifier(
                config, model_type, pos_weight,
                n_estimators=n_estimators, early_stopping=early_stopping,
            ),
        ),
    ])
