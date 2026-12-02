"""Fraud detection prediction API.

Run locally::

    uvicorn src.api.main:app --host 0.0.0.0 --port 8000

Endpoints
---------
GET  /health             liveness + which model is loaded
GET  /model-info         version, threshold, features, recorded metrics
POST /predict            score one or many transactions
GET  /metrics            request / alert counters since start-up
GET  /monitoring/drift   PSI of recent inputs vs the training reference

The model is loaded once, when the application starts, and reused for every
request.

Authentication: if the environment variable ``FRAUD_API_KEY`` is set, every
endpoint except ``/health`` requires the header ``X-API-Key`` with that
value. This is a minimal control for local use; a real deployment should sit
behind the bank's gateway / identity provider and use TLS.
"""

from __future__ import annotations

import logging
import os
import secrets
import time
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from src import __version__
from src.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)
from src.config import load_config, resolve_path
from src.exceptions import InputValidationError, ModelError
from src.inference.predict import ModelBundle, load_model_bundle, predict_fraud
from src.logging_config import setup_logging
from src.monitoring.drift import compute_drift_report
from src.monitoring.service_metrics import ServiceMetrics

logger = logging.getLogger(__name__)

MODEL_INPUT_COLUMNS = ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Reject the request unless it carries the configured API key."""
    expected = os.environ.get("FRAUD_API_KEY")
    if not expected:
        return  # authentication disabled (local development)
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")


def create_app(
    bundle: ModelBundle | None = None,
    config: dict[str, Any] | None = None,
) -> FastAPI:
    """Application factory.

    Args:
        bundle: Pre-loaded model (tests). If None, the production model is
            loaded from the registry at start-up.
        config: Configuration override (tests).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = config or load_config()
        if config is None:
            setup_logging(
                cfg["logging"]["level"],
                resolve_path(cfg["paths"]["logs_dir"]) / "api.log",
            )
        app.state.config = cfg
        app.state.metrics = ServiceMetrics(int(cfg["monitoring"]["window_size"]))
        app.state.bundle = bundle

        if bundle is None:
            try:
                app.state.bundle = load_model_bundle(config=cfg)
            except ModelError as exc:
                # Start anyway so /health can report the problem; /predict
                # answers 503 until a model is available.
                logger.error("Model could not be loaded at start-up: %s", exc)

        if app.state.bundle is not None:
            logger.info("API ready with model version %s", app.state.bundle.version)
        yield
        logger.info("API shutting down")

    app = FastAPI(
        title="Financial Fraud Detection API",
        description="Scores transactions for fraud risk before approval.",
        version=__version__,
        lifespan=lifespan,
    )

    def get_bundle(request: Request) -> ModelBundle:
        current = request.app.state.bundle
        if current is None:
            raise HTTPException(
                status_code=503,
                detail="No model is loaded. Train one with scripts/train.py and restart.",
            )
        return current

    # ------------------------------------------------------ error handling --
    @app.exception_handler(InputValidationError)
    async def handle_validation_error(request: Request, exc: InputValidationError):
        request.app.state.metrics.record_validation_error()
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(error=type(exc).__name__, detail=str(exc)).model_dump(),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        # Full traceback goes to the log; the caller gets no internals.
        logger.exception("Unhandled error on %s", request.url.path)
        request.app.state.metrics.record_server_error()
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                error="InternalServerError", detail="An unexpected error occurred."
            ).model_dump(),
        )

    # ------------------------------------------------------------ endpoints --
    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        current = request.app.state.bundle
        if current is None:
            return HealthResponse(status="model_not_loaded")
        return HealthResponse(status="ok", model_version=current.version)

    @app.get("/model-info", dependencies=[Depends(require_api_key)])
    def model_info(current: ModelBundle = Depends(get_bundle)) -> dict[str, Any]:
        meta = current.metadata
        return {
            "model_version": current.version,
            "created_at": meta.get("created_at"),
            "model_type": meta.get("model_type"),
            "decision_threshold": current.threshold,
            "threshold_selection": meta.get("threshold_selection"),
            "required_inputs": meta.get("required_inputs"),
            "allowed_types": current.allowed_types,
            "model_features": meta.get("model_features"),
            "metrics": meta.get("metrics"),
            "dataset": meta.get("dataset"),
        }

    @app.post(
        "/predict",
        response_model=PredictionResponse,
        responses={401: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
                   503: {"model": ErrorResponse}},
        dependencies=[Depends(require_api_key)],
    )
    def predict(
        payload: PredictionRequest,
        request: Request,
        current: ModelBundle = Depends(get_bundle),
    ) -> PredictionResponse:
        limit = int(request.app.state.config["api"]["max_transactions_per_request"])
        if len(payload.transactions) > limit:
            request.app.state.metrics.record_validation_error()
            raise HTTPException(
                status_code=413,
                detail=f"At most {limit} transactions are accepted per request.",
            )

        started = time.perf_counter()
        frame = pd.DataFrame(
            [t.model_dump(exclude={"transaction_id"}) for t in payload.transactions]
        )
        results, warnings = predict_fraud(frame, current, return_warnings=True)
        latency_ms = (time.perf_counter() - started) * 1000

        request.app.state.metrics.record_prediction(
            results[MODEL_INPUT_COLUMNS],
            results["fraud_probability"].tolist(),
            results["predicted_fraud"].tolist(),
            latency_ms,
        )

        return PredictionResponse(
            model_version=current.version,
            decision_threshold=current.threshold,
            prediction_timestamp=str(results["prediction_timestamp"].iloc[0]),
            predictions=[
                {
                    "transaction_id": transaction.transaction_id,
                    "fraud_probability": float(row.fraud_probability),
                    "predicted_fraud": int(row.predicted_fraud),
                    "prediction": row.prediction,
                }
                for transaction, row in zip(
                    payload.transactions, results.itertuples(index=False)
                )
            ],
            warnings=warnings,
        )

    @app.get("/metrics", dependencies=[Depends(require_api_key)])
    def metrics(request: Request) -> dict[str, Any]:
        snapshot = request.app.state.metrics.snapshot()
        current = request.app.state.bundle
        snapshot["model_version"] = current.version if current else None
        return snapshot

    @app.get("/monitoring/drift", dependencies=[Depends(require_api_key)])
    def drift(request: Request, current: ModelBundle = Depends(get_bundle)) -> dict[str, Any]:
        cfg = request.app.state.config["monitoring"]
        recent = request.app.state.metrics.recent_inputs()
        minimum = int(cfg["min_window_for_drift"])
        if len(recent) < minimum:
            return {
                "status": "insufficient_data",
                "detail": f"{len(recent)} transactions seen; need at least {minimum}.",
            }
        report = compute_drift_report(
            recent,
            current.metadata["reference_profile"],
            warning=float(cfg["psi_warning"]),
            alert=float(cfg["psi_alert"]),
        )
        report["model_version"] = current.version
        return report

    return app


app = create_app()
