"""SHAP explanations for the XGBoost pipeline.

XGBoost computes exact TreeSHAP values natively (``pred_contribs=True``), so
this module does not depend on the separate ``shap`` package. The values are
the same quantity ``shap.TreeExplainer`` returns: each feature's additive
contribution to the prediction, in log-odds.

Reading the output: a positive contribution pushed the score towards fraud,
a negative one towards legitimate. Contributions describe what the model
does, not what causes fraud.
"""

from __future__ import annotations

import pandas as pd
from sklearn.pipeline import Pipeline


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Names of the columns the classifier actually sees."""
    return list(pipeline.named_steps["preprocessor"].get_feature_names_out())


def shap_contributions(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Per-row, per-feature SHAP contributions (log-odds).

    Returns:
        DataFrame indexed like ``X`` with one column per model feature plus
        ``bias`` (the model's baseline log-odds). The row sum equals the
        model's raw log-odds output for that row.

    Raises:
        TypeError: the pipeline's classifier is not an XGBoost model.
    """
    classifier = pipeline.named_steps["classifier"]
    if not hasattr(classifier, "get_booster"):
        raise TypeError("SHAP contributions are implemented for XGBoost models only.")

    import xgboost as xgb

    names = transformed_feature_names(pipeline)
    transformed = pipeline[:-1].transform(X)
    booster = classifier.get_booster()

    kwargs = {}
    best_iteration = getattr(classifier, "best_iteration", None)
    if best_iteration is not None:
        kwargs["iteration_range"] = (0, int(best_iteration) + 1)

    contributions = booster.predict(
        xgb.DMatrix(transformed), pred_contribs=True, **kwargs
    )
    return pd.DataFrame(contributions, columns=names + ["bias"], index=X.index)


def global_importance(contributions: pd.DataFrame) -> pd.Series:
    """Mean absolute SHAP value per feature, largest first."""
    return (
        contributions.drop(columns="bias").abs().mean().sort_values(ascending=False)
    )
