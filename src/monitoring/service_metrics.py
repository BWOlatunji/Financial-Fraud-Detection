"""In-process counters for the prediction service.

Holds only aggregates plus a bounded window of recent *model inputs* (the
five numeric/categorical fields, no identifiers) used for the drift check.
Nothing is written to disk. In a multi-worker deployment each worker has its
own counters; export to Prometheus or similar before scaling out.
"""

from __future__ import annotations

import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any

import pandas as pd


class ServiceMetrics:
    """Thread-safe request / prediction counters."""

    def __init__(self, window_size: int = 5000) -> None:
        self._lock = threading.Lock()
        self._started_at = datetime.now(timezone.utc)
        self._requests = 0
        self._transactions = 0
        self._alerts = 0
        self._validation_errors = 0
        self._server_errors = 0
        self._latency_total_ms = 0.0
        self._latency_max_ms = 0.0
        self._probability_sum = 0.0
        self._window: deque[dict[str, Any]] = deque(maxlen=window_size)

    def record_prediction(self, inputs: pd.DataFrame, probabilities, predictions,
                          latency_ms: float) -> None:
        with self._lock:
            self._requests += 1
            self._transactions += len(inputs)
            self._alerts += int(sum(predictions))
            self._probability_sum += float(sum(probabilities))
            self._latency_total_ms += latency_ms
            self._latency_max_ms = max(self._latency_max_ms, latency_ms)
            self._window.extend(inputs.to_dict(orient="records"))

    def record_validation_error(self) -> None:
        with self._lock:
            self._requests += 1
            self._validation_errors += 1

    def record_server_error(self) -> None:
        with self._lock:
            self._requests += 1
            self._server_errors += 1

    def recent_inputs(self) -> pd.DataFrame:
        with self._lock:
            return pd.DataFrame(list(self._window))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            scored_requests = self._requests - self._validation_errors - self._server_errors
            return {
                "started_at": self._started_at.isoformat(timespec="seconds"),
                "requests_total": self._requests,
                "transactions_scored": self._transactions,
                "alerts_raised": self._alerts,
                "alert_rate": self._alerts / self._transactions if self._transactions else 0.0,
                "mean_fraud_probability": (
                    self._probability_sum / self._transactions if self._transactions else 0.0
                ),
                "validation_errors": self._validation_errors,
                "server_errors": self._server_errors,
                "mean_latency_ms": (
                    self._latency_total_ms / scored_requests if scored_requests > 0 else 0.0
                ),
                "max_latency_ms": self._latency_max_ms,
                "drift_window_size": len(self._window),
            }
