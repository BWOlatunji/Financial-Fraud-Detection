"""Basic monitoring: input drift (PSI) and performance against the baseline.

Data drift
    At training time a compact *reference profile* of the inputs is stored in
    the model metadata (decile edges and bin shares for numeric columns,
    category shares for ``type``). Incoming data is compared with it using
    the Population Stability Index:

        PSI = sum over bins of (actual - expected) * ln(actual / expected)

    Common reading: < 0.10 stable, 0.10-0.25 moderate shift (investigate),
    > 0.25 major shift (model may no longer be valid).

    ``step`` is profiled but reported as "expected": it is a clock, so it
    always drifts.

Performance drift
    Once true labels arrive (confirmed fraud / chargebacks), recompute
    precision and recall and compare with the test metrics stored with the
    model.

This is intentionally lightweight. Evidently AI offers richer reports and
is the suggested next step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.models.evaluate import compute_metrics

_EPS = 1e-4
ALWAYS_DRIFTING = {"step"}


def _numeric_shares(values: np.ndarray, edges: list[float]) -> np.ndarray:
    """Share of values in each bin defined by interior ``edges``."""
    bins = np.searchsorted(np.asarray(edges, dtype=float), values, side="right")
    counts = np.bincount(bins, minlength=len(edges) + 1)
    return counts / max(len(values), 1)


def build_reference_profile(
    df: pd.DataFrame,
    numeric: list[str],
    categorical: list[str],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Summarise the training inputs for later drift checks.

    Returns a JSON-serialisable dict; no individual transactions are stored.
    """
    profile: dict[str, Any] = {"n_rows": int(len(df)), "numeric": {}, "categorical": {}}

    for column in numeric:
        values = df[column].to_numpy(dtype=float)
        quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
        edges = np.unique(quantiles).tolist()
        profile["numeric"][column] = {
            "edges": edges,
            "shares": _numeric_shares(values, edges).tolist(),
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }

    for column in categorical:
        shares = df[column].astype(str).value_counts(normalize=True)
        profile["categorical"][column] = {k: float(v) for k, v in shares.items()}

    return profile


def population_stability_index(expected, actual) -> float:
    """PSI between two share vectors of equal length."""
    expected = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    actual = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _status(psi: float, warning: float, alert: float) -> str:
    if psi >= alert:
        return "alert"
    if psi >= warning:
        return "warning"
    return "ok"


def compute_drift_report(
    df: pd.DataFrame,
    reference: dict[str, Any],
    *,
    warning: float = 0.10,
    alert: float = 0.25,
) -> dict[str, Any]:
    """Compare new inputs with the training reference profile.

    Returns:
        {"n_rows", "overall_status", "features": {name: {"psi", "status"}}}
    """
    features: dict[str, Any] = {}

    for column, ref in reference.get("numeric", {}).items():
        if column not in df.columns:
            continue
        actual = _numeric_shares(df[column].to_numpy(dtype=float), ref["edges"])
        psi = population_stability_index(ref["shares"], actual)
        status = "expected" if column in ALWAYS_DRIFTING else _status(psi, warning, alert)
        features[column] = {"psi": psi, "status": status}

    for column, ref in reference.get("categorical", {}).items():
        if column not in df.columns:
            continue
        actual_shares = df[column].astype(str).value_counts(normalize=True)
        categories = sorted(set(ref) | set(actual_shares.index))
        expected = [ref.get(c, 0.0) for c in categories]
        actual = [float(actual_shares.get(c, 0.0)) for c in categories]
        psi = population_stability_index(expected, actual)
        features[column] = {"psi": psi, "status": _status(psi, warning, alert)}

    statuses = {f["status"] for f in features.values()}
    overall = "alert" if "alert" in statuses else "warning" if "warning" in statuses else "ok"
    return {"n_rows": int(len(df)), "overall_status": overall, "features": features}


def compare_performance(
    y_true,
    y_prob,
    threshold: float,
    baseline: dict[str, Any],
    tolerance: float = 0.05,
) -> dict[str, Any]:
    """Compare live precision/recall with the model's recorded test metrics.

    Args:
        y_true: Confirmed labels for scored transactions.
        y_prob: The probabilities the model produced for them.
        threshold: Decision threshold in use.
        baseline: ``metadata["metrics"]["test"]`` of the deployed model.
        tolerance: Allowed absolute drop before a metric is flagged.

    Returns:
        {"current", "baseline", "degraded": [metric names], "status"}
    """
    current = compute_metrics(y_true, y_prob, threshold)
    degraded = [
        name for name in ("precision", "recall")
        if current[name] < baseline[name] - tolerance
    ]
    return {
        "current": {k: current[k] for k in
                    ("n", "fraud_cases", "prevalence", "precision", "recall", "f1",
                     "alerts", "false_negatives", "false_positives")},
        "baseline": {k: baseline[k] for k in ("precision", "recall", "f1", "prevalence")},
        "degraded": degraded,
        "status": "alert" if degraded else "ok",
    }
