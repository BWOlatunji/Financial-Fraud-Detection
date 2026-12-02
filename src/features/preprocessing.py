"""Preprocessing steps shared by training and inference.

Because these steps live inside the fitted scikit-learn ``Pipeline``, the
serving code never re-implements a transformation by hand: it calls
``pipeline.predict_proba(raw_dataframe)`` and gets exactly what training did.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import categorical_features, numeric_features
from src.features.engineering import add_engineered_features


def build_feature_step() -> FunctionTransformer:
    """Stateless step that appends the engineered columns."""
    return FunctionTransformer(add_engineered_features, validate=False)


def build_preprocessor(config: dict[str, Any], scale_numeric: bool = False) -> ColumnTransformer:
    """Column selection + encoding.

    Args:
        config: Project configuration.
        scale_numeric: Apply ``log1p`` then standardisation to numeric
            columns. Needed for linear models; tree models do not need it.

    The one-hot categories are fixed from the config rather than learned, so
    the output columns are identical for every training window (an early
    walk-forward fold may contain no DEBIT rows, for example).
    ``handle_unknown="ignore"`` is a second line of defence only: unknown
    types are rejected earlier by input validation.
    """
    numeric = numeric_features(config)
    categorical = categorical_features(config)
    allowed_types = list(config["features"]["allowed_types"])

    if scale_numeric:
        numeric_step: Any = Pipeline([
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scale", StandardScaler()),
        ])
    else:
        numeric_step = "passthrough"

    return ColumnTransformer(
        transformers=[
            ("num", numeric_step, numeric),
            (
                "cat",
                OneHotEncoder(
                    categories=[allowed_types],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                categorical,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
