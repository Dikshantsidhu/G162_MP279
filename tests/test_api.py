"""Unit and API tests for the MP279 FastAPI service using TestClient."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import app, logger  # noqa: E402


def _valid_payload() -> dict[str, object]:
    return {
        "cards_attached": 1200,
        "working_hours": 7.5,
        "biometric_failures": 15,
        "temp_c": 34.2,
        "stock_kg_morning": 1650.0,
        "days_to_month_end": 12,
        "shop_area": "urban",
        "block": "Block North",
    }


def test_health_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_payload_returns_non_negative_prediction() -> None:
    with TestClient(app) as client:
        response = client.post("/predict", json=_valid_payload())
    assert response.status_code == 200
    body = response.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)
    assert body["prediction"] >= 0.0


def test_predict_accepts_boundary_values() -> None:
    payload = _valid_payload()
    payload["temp_c"] = 80.0
    payload["working_hours"] = 1.5
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] >= 0.0


def test_predict_rejects_temp_above_80_before_model() -> None:
    class _FailIfCalledModel:
        def predict(self, _df: object) -> list[float]:
            raise AssertionError("Model must not be called when temp_c > 80")

    original_model = getattr(app.state, "model", None)
    app.state.model = _FailIfCalledModel()
    try:
        payload = _valid_payload()
        payload["temp_c"] = 80.1
        client = TestClient(app)
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
    finally:
        app.state.model = original_model


def test_predict_rejects_working_hours_below_1_5_before_model() -> None:
    class _FailIfCalledModel:
        def predict(self, _df: object) -> list[float]:
            raise AssertionError("Model must not be called when working_hours < 1.5")

    original_model = getattr(app.state, "model", None)
    app.state.model = _FailIfCalledModel()
    try:
        payload = _valid_payload()
        payload["working_hours"] = 1.49
        client = TestClient(app)
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
    finally:
        app.state.model = original_model


def test_predict_rejects_missing_required_field() -> None:
    payload = _valid_payload()
    del payload["block"]
    with TestClient(app) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_predict_emits_structured_json_log(caplog: object) -> None:
    records: list[str] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(logger.handlers[0].format(record))

    handler = _ListHandler()
    logger.addHandler(handler)
    try:
        with TestClient(app) as client:
            response = client.post("/predict", json=_valid_payload())
        assert response.status_code == 200
        assert len(records) == 1
        parsed = json.loads(records[0])
        assert parsed["event"] == "prediction"
        assert parsed["block"] == "Block North"
        assert isinstance(parsed["prediction"], float)
    finally:
        logger.removeHandler(handler)

