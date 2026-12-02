"""Data-drift report with Evidently.

The lightweight PSI checks in ``src/monitoring/drift.py`` run inside the API
and need only the summary stored with the model. This module produces the
fuller, visual report the mentor suggested: per-feature distributions,
statistical drift tests and, when scores are supplied, drift in the model's
output.

Evidently needs rows on both sides, so the reference is a sample of the
training period (see ``scripts/evidently_report.py``). Install with
``pip install -r requirements-tracking.txt``. Both the current API
(Evidently 0.7+) and the legacy one (0.4-0.6) are supported.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

MONITORED_COLUMNS = ["type", "amount", "oldbalanceOrg", "oldbalanceDest", "hour_of_day"]
SCORE_COLUMN = "fraud_score"


def prepare_frame(transactions: pd.DataFrame, scores=None) -> pd.DataFrame:
    """Select the monitored inputs (no identifiers) and add the model score.

    ``step`` is replaced by ``hour_of_day``: ``step`` is a clock and always
    drifts, which would hide real changes.
    """
    frame = pd.DataFrame({
        "type": transactions["type"].astype(str).to_numpy(),
        "amount": transactions["amount"].astype(float).to_numpy(),
        "oldbalanceOrg": transactions["oldbalanceOrg"].astype(float).to_numpy(),
        "oldbalanceDest": transactions["oldbalanceDest"].astype(float).to_numpy(),
        "hour_of_day": (transactions["step"].astype(int) % 24).to_numpy(),
    })
    if scores is not None:
        frame[SCORE_COLUMN] = pd.Series(scores, dtype=float).to_numpy()
    return frame


def _summarise(payload: Any) -> dict[str, Any]:
    """Pull 'how many columns drifted' out of a report's dict, if present."""
    def walk(node):
        if isinstance(node, dict):
            yield node
            for value in node.values():
                yield from walk(value)
        elif isinstance(node, list):
            for value in node:
                yield from walk(value)

    for node in walk(payload):
        # Evidently 0.7+: DriftedColumnsCount -> {"value": {"count", "share"}}
        value = node.get("value")
        if isinstance(value, dict) and {"count", "share"} <= set(value):
            name = str(node.get("metric_name", node.get("metric_id", "")))
            if "Drift" in name:
                return {"drifted_columns": int(value["count"]),
                        "drifted_share": float(value["share"])}
        # Legacy: DatasetDriftMetric -> {"number_of_drifted_columns", "share_of_drifted_columns"}
        if "number_of_drifted_columns" in node:
            return {"drifted_columns": int(node["number_of_drifted_columns"]),
                    "drifted_share": float(node.get("share_of_drifted_columns", 0.0))}
    return {}


def build_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_path: str | Path,
) -> dict[str, Any]:
    """Write an Evidently data-drift HTML report.

    Args:
        reference: Baseline rows (from ``prepare_frame``), e.g. a training sample.
        current: Rows to check (from ``prepare_frame``).
        output_path: Where to write the HTML.

    Returns:
        ``{"html": path, "drifted_columns"?: int, "drifted_share"?: float}``

    Raises:
        ImportError: Evidently is not installed.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:  # Evidently 0.7+
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report([DataDriftPreset()]).run(
            current_data=current, reference_data=reference
        )
        snapshot.save_html(str(output_path))
        try:
            payload = snapshot.dict()
        except Exception:  # summary is optional
            payload = {}
    except ImportError:  # legacy API
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(str(output_path))
        payload = report.as_dict()

    summary = {"html": str(output_path), **_summarise(payload)}
    logger.info("Evidently drift report written to %s %s", output_path,
                {k: v for k, v in summary.items() if k != "html"})
    return summary
