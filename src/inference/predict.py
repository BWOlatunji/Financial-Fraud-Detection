"""Load a trained model and score new transactions.

Typical use::

    from src.inference.predict import load_model_bundle, predict_fraud

    bundle = load_model_bundle()          # once, at start-up
    results = predict_fraud(df, bundle)   # for every batch / request

Input schema (one row per transaction; one row or many are both supported)
---------------------------------------------------------------------------
======================  =========  =============================================
column                  type       rule
======================  =========  =============================================
step                    integer    >= 1 (hour index since the start of the log)
type                    string     one of the model's ``allowed_types``
amount                  number     >= 0, finite
oldbalanceOrg           number     >= 0, finite (sender balance BEFORE)
oldbalanceDest          number     >= 0, finite (recipient balance BEFORE)
======================  =========  =============================================

Extra columns (e.g. a transaction id) are carried through to the output
untouched and are never passed to the model.

Output schema: the input columns plus
---------------------------------------------------------------------------
======================  =========  =============================================
fraud_probability       float      model score in [0, 1]
predicted_fraud         int        1 if score >= decision_threshold else 0
prediction              string     "Potential Fraud" / "Likely Legitimate"
decision_threshold      float      threshold applied (saved with the model)
model_version           string     registry version that produced the score
prediction_timestamp    string     UTC ISO-8601 time of scoring
======================  =========  =============================================

About the threshold: ``fraud_probability`` is a ranking score, not a
calibrated real-world probability (class weighting inflates it). The
threshold was chosen on validation data during training and is stored with
the model; it is not 0.5 and must not be changed here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, resolve_path
from src.data.validation import validate_transactions
from src.models.registry import load_model_version

logger = logging.getLogger(__name__)

LABELS = {0: "Likely Legitimate", 1: "Potential Fraud"}


@dataclass
class ModelBundle:
    """Everything needed to score transactions with one model version."""

    pipeline: Any
    threshold: float
    version: str
    metadata: dict[str, Any] = field(default_factory=dict)
    allow_negative_balances: bool = False
    max_rows: int | None = None

    @property
    def allowed_types(self) -> list[str]:
        return list(self.metadata.get("allowed_types", []))

    @property
    def training_ranges(self) -> dict[str, dict[str, float]]:
        numeric = self.metadata.get("reference_profile", {}).get("numeric", {})
        return {c: {"min": v["min"], "max": v["max"]} for c, v in numeric.items()}


def load_model_bundle(
    version: str | None = None,
    models_dir: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> ModelBundle:
    """Load a registered model version (default: the production version).

    Call this once when the application starts and reuse the result;
    do not call it per transaction.

    Raises:
        ModelNotFoundError: nothing registered / version does not exist.
        ModelIntegrityError: artifact checksum does not match the registry.
    """
    config = config or load_config()
    models_dir = resolve_path(models_dir or config["paths"]["models_dir"])
    pipeline, threshold, metadata = load_model_version(models_dir, version)
    return ModelBundle(
        pipeline=pipeline,
        threshold=threshold,
        version=metadata["model_version"],
        metadata=metadata,
        allow_negative_balances=bool(config["validation"]["allow_negative_balances"]),
        max_rows=config["validation"].get("max_batch_size"),
    )


def predict_fraud(
    transactions: pd.DataFrame,
    model_bundle: ModelBundle,
    *,
    return_warnings: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, list[str]]:
    """Validate, score and classify new transactions.

    Args:
        transactions: DataFrame matching the input schema in the module
            docstring. One or many rows.
        model_bundle: Result of :func:`load_model_bundle`.
        return_warnings: Also return the list of "valid but unusual" notes.

    Returns:
        A copy of ``transactions`` with the output columns listed in the
        module docstring appended (and the warnings list if requested).
        The input DataFrame is not modified.

    Raises:
        InputValidationError (a ``ValueError``) subclasses:
            InvalidInputTypeError, EmptyInputError, MissingColumnsError,
            MissingValuesError, UnsupportedTransactionTypeError,
            InvalidValueError.
    """
    try:
        clean, warnings = validate_transactions(
            transactions,
            model_bundle.allowed_types,
            allow_negative_balances=model_bundle.allow_negative_balances,
            max_rows=model_bundle.max_rows,
            training_ranges=model_bundle.training_ranges,
        )
    except ValueError as exc:
        # Message contains column names and row positions only.
        logger.warning("Input validation failed (%s): %s", type(exc).__name__, exc)
        raise

    try:
        probabilities = model_bundle.pipeline.predict_proba(clean)[:, 1]
    except Exception:
        logger.exception("Unexpected error while scoring with model %s", model_bundle.version)
        raise

    predictions = (probabilities >= model_bundle.threshold).astype(int)

    results = transactions.copy()
    results["fraud_probability"] = probabilities
    results["predicted_fraud"] = predictions
    results["prediction"] = results["predicted_fraud"].map(LABELS)
    results["decision_threshold"] = model_bundle.threshold
    results["model_version"] = model_bundle.version
    results["prediction_timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")

    logger.info(
        "Scored %d transaction(s) with model %s: %d flagged as potential fraud",
        len(results), model_bundle.version, int(predictions.sum()),
    )

    if return_warnings:
        return results, warnings
    return results
