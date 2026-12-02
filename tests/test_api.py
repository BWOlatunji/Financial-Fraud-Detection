"""API tests. They use FastAPI's in-process TestClient: no server needed."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from src.api.main import create_app  # noqa: E402

TRANSFER = {"step": 700, "type": "TRANSFER", "amount": 500000.0,
            "oldbalanceOrg": 500000.0, "oldbalanceDest": 0.0}
PAYMENT = {"transaction_id": "txn-2", "step": 700, "type": "PAYMENT", "amount": 150.0,
           "oldbalanceOrg": 20000.0, "oldbalanceDest": 0.0}


@pytest.fixture
def client(bundle, config, monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    with TestClient(create_app(bundle=bundle, config=config)) as test_client:
        yield test_client


def test_health_reports_loaded_model(client, bundle):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": bundle.version}


def test_model_info(client, bundle):
    body = client.get("/model-info").json()
    assert body["model_version"] == bundle.version
    assert body["decision_threshold"] == bundle.threshold
    assert body["required_inputs"] == ["step", "type", "amount", "oldbalanceOrg", "oldbalanceDest"]
    assert "test" in body["metrics"]


def test_predict_single_transaction(client, bundle):
    response = client.post("/predict", json={"transactions": [TRANSFER]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == bundle.version
    assert body["decision_threshold"] == bundle.threshold
    assert body["prediction_timestamp"]
    assert len(body["predictions"]) == 1
    prediction = body["predictions"][0]
    assert 0.0 <= prediction["fraud_probability"] <= 1.0
    assert prediction["predicted_fraud"] in (0, 1)
    assert prediction["prediction"] in ("Likely Legitimate", "Potential Fraud")


def test_predict_batch_preserves_order_and_ids(client):
    response = client.post("/predict", json={"transactions": [TRANSFER, PAYMENT, TRANSFER]})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert [p["transaction_id"] for p in predictions] == [None, "txn-2", None]
    assert predictions[0]["fraud_probability"] == predictions[2]["fraud_probability"]


@pytest.mark.parametrize("patch", [
    {"type": "WITHDRAWAL"},           # unsupported type
    {"amount": -5},                   # negative amount
    {"oldbalanceOrg": -1},            # negative balance
    {"step": 0},                      # invalid step
    {"amount": "lots"},               # non-numeric
    {"amount": None},                 # missing value
    {"newbalanceOrig": 0.0},          # post-transaction field is not accepted
])
def test_predict_rejects_invalid_transaction(client, patch):
    response = client.post("/predict", json={"transactions": [{**TRANSFER, **patch}]})
    assert response.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in TRANSFER.items() if k != "oldbalanceDest"}
    assert client.post("/predict", json={"transactions": [incomplete]}).status_code == 422


def test_predict_rejects_empty_list(client):
    assert client.post("/predict", json={"transactions": []}).status_code == 422


def test_predict_rejects_oversized_request(bundle, config, monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    small = {**config, "api": {"max_transactions_per_request": 2}}
    with TestClient(create_app(bundle=bundle, config=small)) as client:
        response = client.post("/predict", json={"transactions": [TRANSFER] * 3})
    assert response.status_code == 413


def test_metrics_count_requests(client):
    client.post("/predict", json={"transactions": [TRANSFER, PAYMENT]})
    client.post("/predict", json={"transactions": [PAYMENT]})
    body = client.get("/metrics").json()
    assert body["transactions_scored"] == 3
    assert body["requests_total"] == 2
    assert 0.0 <= body["alert_rate"] <= 1.0


def test_drift_endpoint_needs_enough_data(client):
    assert client.get("/monitoring/drift").json()["status"] == "insufficient_data"


def test_drift_endpoint_reports_after_enough_traffic(bundle, config, monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    cfg = {**config, "monitoring": {**config["monitoring"], "min_window_for_drift": 5}}
    with TestClient(create_app(bundle=bundle, config=cfg)) as client:
        client.post("/predict", json={"transactions": [TRANSFER, PAYMENT] * 5})
        body = client.get("/monitoring/drift").json()
    assert body["overall_status"] in ("ok", "warning", "alert")
    assert "amount" in body["features"]


def test_api_key_is_enforced_when_configured(bundle, config, monkeypatch):
    monkeypatch.setenv("FRAUD_API_KEY", "secret-key")
    with TestClient(create_app(bundle=bundle, config=config)) as client:
        payload = {"transactions": [TRANSFER]}
        assert client.post("/predict", json=payload).status_code == 401
        assert client.post("/predict", json=payload,
                           headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.post("/predict", json=payload,
                           headers={"X-API-Key": "secret-key"}).status_code == 200
        assert client.get("/health").status_code == 200  # health stays open


def test_service_reports_missing_model(config, tmp_path, monkeypatch):
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    empty = {**config, "paths": {**config["paths"], "models_dir": str(tmp_path / "none")}}
    # bundle=None + empty registry -> the app starts but cannot predict.
    app = create_app(bundle=None, config=empty)
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "model_not_loaded"
        assert client.post("/predict", json={"transactions": [TRANSFER]}).status_code == 503
