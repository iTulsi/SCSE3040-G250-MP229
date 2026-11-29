import json
from io import StringIO

import pytest
from fastapi.testclient import TestClient

from app.main import PredictionJsonFormatter, app, prediction_logger

client = TestClient(app)

VALID_PAYLOAD = {
    "distance_km": 1500.0,
    "weight_kg": 12.5,
    "hub_backlog": 1200,
    "pin_code_tier": 2,
    "declared_value_rs": 8500.0,
    "transfers": 2,
    "service": "standard",
    "destination": "Tier-2",
}


def test_health_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json().get("status") == "ok"


def test_predict_valid():
    resp = client.post("/predict", json=VALID_PAYLOAD)
    assert resp.status_code == 200
    assert "delivery_days" in resp.json()


def test_predict_rejects_distance_over_4500():
    bad = {**VALID_PAYLOAD, "distance_km": 4501.0}
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_rejects_negative_weight():
    bad = {**VALID_PAYLOAD, "weight_kg": -1.0}
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


@pytest.fixture
def prediction_log(monkeypatch: pytest.MonkeyPatch) -> StringIO:
    stream = StringIO()
    handlers = [
        handler
        for handler in prediction_logger.handlers
        if isinstance(handler.formatter, PredictionJsonFormatter)
    ]
    assert len(handlers) == 1, "Expected exactly one JSON output handler"
    monkeypatch.setattr(handlers[0], "stream", stream)
    return stream


def test_successful_prediction_logs_one_json_event(prediction_log):
    response = client.post("/predict", json=VALID_PAYLOAD)

    assert response.status_code == 200
    lines = prediction_log.getvalue().splitlines()
    assert len(lines) == 1

    event = json.loads(lines[0])
    assert set(event) == {
        "timestamp", "level", "event", "delivery_days",
    }
    assert event["timestamp"] > 0
    assert event["level"] == "INFO"
    assert event["event"] == "prediction"
    assert event["delivery_days"] == response.json()["delivery_days"]


@pytest.mark.parametrize(
    ("field", "value"),
    [("distance_km", 4501), ("weight_kg", -1)],
)
def test_rejected_request_has_no_prediction_log(prediction_log, field, value):
    response = client.post(
        "/predict",
        json={**VALID_PAYLOAD, field: value},
    )

    assert response.status_code == 422
    assert prediction_log.getvalue() == ""


def test_health_has_no_prediction_log(prediction_log):
    response = client.get("/health")

    assert response.status_code == 200
    assert prediction_log.getvalue() == ""
