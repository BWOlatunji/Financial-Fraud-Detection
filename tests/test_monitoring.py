"""Drift detection and performance monitoring."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring.drift import (
    build_reference_profile,
    compare_performance,
    compute_drift_report,
    population_stability_index,
)
from src.monitoring.service_metrics import ServiceMetrics

NUMERIC = ["step", "amount", "oldbalanceOrg", "oldbalanceDest"]


@pytest.fixture(scope="module")
def reference(sample_df):
    return build_reference_profile(sample_df, NUMERIC, ["type"], n_bins=10)


def test_psi_is_zero_for_identical_distributions():
    assert population_stability_index([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == pytest.approx(0.0)


def test_psi_grows_with_shift():
    small = population_stability_index([0.5, 0.5], [0.45, 0.55])
    large = population_stability_index([0.5, 0.5], [0.1, 0.9])
    assert 0 < small < large


def test_reference_profile_is_serialisable_and_has_no_rows(reference, sample_df):
    text = json.dumps(reference)
    assert reference["n_rows"] == len(sample_df)
    assert len(text) < 5000  # aggregates only, not transactions
    for column in NUMERIC:
        assert sum(reference["numeric"][column]["shares"]) == pytest.approx(1.0)


def test_no_drift_on_same_distribution(reference, sample_df):
    report = compute_drift_report(sample_df.sample(3000, random_state=0), reference)
    for column in ("amount", "oldbalanceOrg", "oldbalanceDest", "type"):
        assert report["features"][column]["status"] == "ok"
    assert report["overall_status"] == "ok"


def test_detects_amount_drift(reference, sample_df):
    shifted = sample_df.sample(3000, random_state=0).assign(
        amount=lambda d: d["amount"] * 20
    )
    report = compute_drift_report(shifted, reference)
    assert report["features"]["amount"]["status"] == "alert"
    assert report["overall_status"] == "alert"


def test_detects_transaction_type_drift(reference, sample_df):
    shifted = sample_df.sample(3000, random_state=0).assign(type="TRANSFER")
    report = compute_drift_report(shifted, reference)
    assert report["features"]["type"]["status"] == "alert"


def test_step_drift_is_reported_as_expected(reference, sample_df):
    late = sample_df[sample_df["step"] > 650]
    report = compute_drift_report(late, reference)
    assert report["features"]["step"]["status"] == "expected"


def test_performance_degradation_is_flagged():
    baseline = {"precision": 0.8, "recall": 0.95, "f1": 0.87, "prevalence": 0.01}
    y_true = np.array([1] * 10 + [0] * 90)
    good = np.array([0.9] * 10 + [0.1] * 90)
    bad = np.array([0.9] * 4 + [0.1] * 6 + [0.1] * 90)

    assert compare_performance(y_true, good, 0.5, baseline)["status"] == "ok"
    result = compare_performance(y_true, bad, 0.5, baseline)
    assert result["status"] == "alert"
    assert "recall" in result["degraded"]


def test_service_metrics_counters():
    metrics = ServiceMetrics(window_size=3)
    inputs = pd.DataFrame({"step": [1, 2], "type": ["PAYMENT", "TRANSFER"],
                           "amount": [1.0, 2.0], "oldbalanceOrg": [1.0, 2.0],
                           "oldbalanceDest": [0.0, 0.0]})
    metrics.record_prediction(inputs, [0.1, 0.9], [0, 1], latency_ms=4.0)
    metrics.record_prediction(inputs, [0.2, 0.3], [0, 0], latency_ms=6.0)
    metrics.record_validation_error()

    snapshot = metrics.snapshot()
    assert snapshot["requests_total"] == 3
    assert snapshot["transactions_scored"] == 4
    assert snapshot["alerts_raised"] == 1
    assert snapshot["alert_rate"] == pytest.approx(0.25)
    assert snapshot["validation_errors"] == 1
    assert snapshot["mean_latency_ms"] == pytest.approx(5.0)
    assert snapshot["drift_window_size"] == 3  # bounded window
    assert len(metrics.recent_inputs()) == 3
