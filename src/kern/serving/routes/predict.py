"""Single and batch prediction endpoints."""

from datetime import UTC
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, Request

from kern.data.features import build_features
from kern.serving.ratelimit import rate_limit
from kern.serving.runtime import (
    predict_with_canary,
    record_telemetry,
    shadow_predict,
)
from kern.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)

router = APIRouter()


@router.post(
    "/predict", response_model=PredictionResponse, dependencies=[Depends(rate_limit)]
)
def predict(payload: PredictionRequest, request: Request):
    request_id = str(uuid4())
    current = request.app.state.current

    input_df = pd.DataFrame([payload.model_dump()])
    features = build_features(input_df)

    start = perf_counter()
    served, predictions, canary_fallback = predict_with_canary(request.app, features)
    latency_ms = (perf_counter() - start) * 1000
    prediction = predictions[0]

    # Naive input is read as UTC: the column is timestamptz and the training data
    # is UTC, so letting the session timezone decide would silently shift hours.
    target_ts = payload.timestamp
    if target_ts.tzinfo is None:
        target_ts = target_ts.replace(tzinfo=UTC)

    record_telemetry(
        request.app,
        served,
        request_id=request_id,
        endpoint="predict",
        batch_size=1,
        duration_ms=latency_ms,
        predictions=np.asarray([prediction]),
        feature_frame=features,
        target_ts=target_ts,
        canary_fallback=canary_fallback,
    )

    shadow_predict(
        request.app,
        current=current,
        request_id=request_id,
        endpoint="predict",
        features=features,
        batch_size=1,
        target_ts=target_ts,
    )

    return PredictionResponse(
        request_id=request_id,
        model_version=served.version,
        prediction_mw=float(prediction),
        inference_latency_ms=latency_ms,
    )


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    dependencies=[Depends(rate_limit)],
)
def predict_batch(payload: BatchPredictionRequest, request: Request):
    request_id = str(uuid4())
    current = request.app.state.current
    start = perf_counter()

    # Convert records to DataFrame efficiently
    input_df = pd.DataFrame([r.model_dump() for r in payload.records])

    # Vectorized feature engineering
    features = build_features(input_df)

    # Single model call for the whole batch
    served, predictions, canary_fallback = predict_with_canary(request.app, features)

    # Ensure predictions are finite
    predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)

    processing_time_ms = (perf_counter() - start) * 1000

    # No target_ts: one event covers up to 256 distinct target hours, so it cannot
    # be attributed to a single outcome. Batch requests are excluded from
    # performance reporting by design.
    record_telemetry(
        request.app,
        served,
        request_id=request_id,
        endpoint="predict/batch",
        batch_size=len(payload.records),
        duration_ms=processing_time_ms,
        predictions=predictions,
        feature_frame=features,
        canary_fallback=canary_fallback,
    )

    shadow_predict(
        request.app,
        current=current,
        request_id=request_id,
        endpoint="predict/batch",
        features=features,
        batch_size=len(payload.records),
    )

    return BatchPredictionResponse(
        request_id=request_id,
        model_version=served.version,
        batch_size=len(payload.records),
        total_processing_time_ms=processing_time_ms,
        predictions=[float(p) for p in predictions],
    )
