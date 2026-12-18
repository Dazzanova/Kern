"""Pydantic request and response models for the serving API."""

from datetime import datetime

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    timestamp: datetime
    temperature_c: float
    humidity_pct: float = Field(ge=0, le=100)


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    prediction_mw: float
    inference_latency_ms: float


class BatchPredictionRequest(BaseModel):
    records: list[PredictionRequest] = Field(..., min_length=1, max_length=256)


class BatchPredictionResponse(BaseModel):
    request_id: str
    model_version: str
    batch_size: int
    total_processing_time_ms: float
    predictions: list[float]


class OutcomeObservation(BaseModel):
    target_ts: datetime
    actual_mw: float


class OutcomeRequest(BaseModel):
    observations: list[OutcomeObservation] = Field(..., min_length=1, max_length=1000)
