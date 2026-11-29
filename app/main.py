"""FastAPI prediction service for MP279 Ration Shop Distribution (Surat)."""

from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mp279.config import load_params  # noqa: E402


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON strings for stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)


def _configure_logger() -> logging.Logger:
    log = logging.getLogger("mp279.api")
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return log


logger = _configure_logger()


def _resolve_params() -> dict[str, Any]:
    params_path = Path(os.getenv("PARAMS_PATH", PROJECT_ROOT / "params.yaml"))
    if not params_path.is_absolute():
        params_path = PROJECT_ROOT / params_path
    return load_params(params_path)


def _resolve_model_path(params: dict[str, Any]) -> Path:
    raw_path = os.getenv("MODEL_PATH", params["model"]["artifact_path"])
    model_path = Path(raw_path)
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    return model_path


def load_service_model(params: dict[str, Any] | None = None) -> Any:
    """Load the serialized champion scikit-learn pipeline from disk."""
    cfg = params or _resolve_params()
    model_path = _resolve_model_path(cfg)
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found at {model_path}")
    return joblib.load(model_path)


class PredictRequest(BaseModel):
    """Input schema for POST /predict enforcing the client's validation rules."""

    cards_attached: int = Field(..., ge=0, description="Ration cards at the shop")
    working_hours: float = Field(..., ge=1.5, description="Hours the shop was open (must be >= 1.5)")
    biometric_failures: int = Field(..., ge=0, description="Failed fingerprint checks")
    temp_c: float = Field(..., le=80.0, description="Maximum temperature in deg C (must be <= 80)")
    stock_kg_morning: float = Field(..., ge=0.0, description="Grain in stock at opening in kg")
    days_to_month_end: int = Field(..., ge=0, description="Days to the month's end")
    shop_area: str = Field(..., min_length=1, description="Kind of area (urban, rural, tribal)")
    block: str = Field(..., min_length=1, description="Development block (Block North, Block South, Block East)")


class PredictResponse(BaseModel):
    """Output schema for POST /predict."""

    prediction: float = Field(..., ge=0.0, description="Predicted daily grain distributed in kg")


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Preload params and champion model on application startup."""
    params = _resolve_params()
    application.state.params = params
    if getattr(application.state, "model", None) is None:
        application.state.model = load_service_model(params)
    yield


app = FastAPI(
    title="MP279 Ration Shop Distribution API",
    version="1.0.0",
    description="Predicts daily grain_kg distributed by fair price shops in Surat.",
    lifespan=lifespan,
)


def _get_params(application: FastAPI) -> dict[str, Any]:
    params = getattr(application.state, "params", None)
    if params is None:
        params = _resolve_params()
        application.state.params = params
    return params


def _get_model(application: FastAPI) -> Any:
    model = getattr(application.state, "model", None)
    if model is None:
        params = _get_params(application)
        model = load_service_model(params)
        application.state.model = model
    return model


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Liveness and readiness check endpoint."""
    model_loaded = getattr(request.app.state, "model", None) is not None
    if not model_loaded:
        try:
            _get_model(request.app)
            model_loaded = True
        except FileNotFoundError:
            model_loaded = False
    return {"status": "ok", "model_loaded": model_loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, request: Request) -> PredictResponse:
    """Predict daily grain_kg from shop features."""
    try:
        params = _get_params(request.app)
        model = _get_model(request.app)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    features = list(params["model"]["features"])
    row = payload.model_dump()

    spelling_map = params.get("cleaning", {}).get("spelling", {}).get("mapping", {})
    normalized_area = row["shop_area"].strip().lower()
    row["shop_area"] = spelling_map.get(normalized_area, normalized_area)
    row["block"] = row["block"].strip()

    input_df = pd.DataFrame([row])[features]
    raw_pred = float(model.predict(input_df)[0])
    prediction = float(np.clip(raw_pred, 0.0, None))

    logger.info(
        "prediction_served",
        extra={
            "extra_fields": {
                "event": "prediction",
                "block": row["block"],
                "shop_area": row["shop_area"],
                "prediction": round(prediction, 4),
            }
        },
    )
    return PredictResponse(prediction=round(prediction, 4))

