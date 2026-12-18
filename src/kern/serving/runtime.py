"""Shared serving runtime: state, telemetry, routing, and recovery actions.

Everything here is transport-agnostic — no FastAPI routes live in this module.
The route modules compose these helpers; `app.py` wires the whole process.
"""

import logging
import random
import secrets
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from xgboost import XGBRegressor

from kern import canary, retraining, rollback, scaling, shadow
from kern.registry import ModelNotFound, ModelVersion, RegistryError, load_version
from kern.serving.metrics import set_served_version
from kern.telemetry import PredictionEvent, TelemetryRecorder

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelState:
    """Everything a request needs to serve, replaced wholesale on promotion.

    Handlers capture this once at the top. Because it is frozen and swapped rather
    than mutated, a request that began under one version finishes under it even if
    a promotion lands mid-flight. No lock is needed on the read path.
    """

    name: str
    version: str
    model: XGBRegressor
    reference_profile: dict[str, dict[str, float]]
    reference_sample: dict[str, list[float]] | None


def load_shadow(
    pool, store, model_name: str, production: ModelVersion
) -> ModelState | None:
    """Restore the persisted shadow, clearing an assignment that cannot be served."""
    version = shadow.get_assignment(pool, model_name)
    if version is None:
        return None

    def clear(reason: str) -> None:
        logger.warning("clearing shadow %s %s: %s", model_name, version, reason)
        try:
            shadow.detach(pool, model_name)
        except Exception:
            logger.exception("failed to clear the shadow assignment")

    if version == production.version:
        clear("it is already the production version")
        return None

    try:
        model, record = load_version(pool, store, model_name, version)
    except (ModelNotFound, RegistryError) as error:
        clear(str(error))
        return None

    if record.feature_schema != production.feature_schema:
        clear("feature schema differs from production")
        return None

    return ModelState(
        name=record.name,
        version=record.version,
        model=model,
        reference_profile=record.reference_profile,
        reference_sample=record.reference_sample,
    )


def load_canary(
    pool, store, model_name: str, production: ModelVersion
) -> tuple[ModelState | None, float | None]:
    """Restore the persisted canary, clearing an assignment that cannot be served."""
    assignment = canary.get_assignment(pool, model_name)
    if assignment is None:
        return None, None

    version = assignment["version"]

    def clear(reason: str) -> None:
        logger.warning("clearing canary %s %s: %s", model_name, version, reason)
        try:
            canary.detach(pool, model_name)
        except Exception:
            logger.exception("failed to clear the canary assignment")

    if version == production.version:
        clear("it is already the production version")
        return None, None

    try:
        model, record = load_version(pool, store, model_name, version)
    except (ModelNotFound, RegistryError) as error:
        clear(str(error))
        return None, None

    if record.feature_schema != production.feature_schema:
        clear("feature schema differs from production")
        return None, None

    return (
        ModelState(
            name=record.name,
            version=record.version,
            model=model,
            reference_profile=record.reference_profile,
            reference_sample=record.reference_sample,
        ),
        assignment["fraction"],
    )


def record_telemetry(
    app: FastAPI,
    served: ModelState,
    *,
    request_id: str,
    endpoint: str,
    batch_size: int,
    duration_ms: float,
    predictions: np.ndarray,
    feature_frame: pd.DataFrame,
    target_ts: datetime | None = None,
    canary_fallback: bool = False,
) -> None:
    """Hand off telemetry without blocking the request.

    `feature_frame` must be the output of `build_features`: its columns are numeric
    and match the reference profile. Values are cast to plain floats because pandas
    returns NumPy scalars, which `json.dumps` (used by `Jsonb`) cannot serialize.

    Telemetry is best-effort: a recorder failure must never fail a prediction.
    """
    try:
        recorder: TelemetryRecorder = app.state.recorder
        snapshot = {key: float(value) for key, value in feature_frame.iloc[0].items()}
        recorder.record(
            PredictionEvent(
                request_id=request_id,
                model_name=app.state.settings.model_name,
                model_version=served.version,
                endpoint=endpoint,
                batch_size=batch_size,
                duration_ms=duration_ms,
                prediction_min=float(predictions.min()),
                prediction_mean=float(predictions.mean()),
                prediction_max=float(predictions.max()),
                features=snapshot,
                target_ts=target_ts,
                canary_fallback=canary_fallback,
            )
        )
    except Exception:
        logger.exception("failed to record telemetry for %s", request_id)


def shadow_predict(
    app: FastAPI,
    *,
    current: ModelState,
    request_id: str,
    endpoint: str,
    features: pd.DataFrame,
    batch_size: int,
    target_ts: datetime | None = None,
) -> None:
    """Predict with the shadow and enqueue the result.

    Runs after the production response is built. Any failure here is logged and
    swallowed: a comparison is never worth failing a served prediction.
    """
    shadow_state = getattr(app.state, "shadow", None)
    if shadow_state is None:
        return

    try:
        start = perf_counter()
        predictions = shadow_state.model.predict(features)
        duration_ms = (perf_counter() - start) * 1000
        predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)

        app.state.shadow_recorder.record(
            shadow.ShadowEvent(
                request_id=request_id,
                model_name=shadow_state.name,
                model_version=shadow_state.version,
                production_version=current.version,
                endpoint=endpoint,
                batch_size=batch_size,
                duration_ms=duration_ms,
                prediction_min=float(predictions.min()),
                prediction_mean=float(predictions.mean()),
                prediction_max=float(predictions.max()),
                target_ts=target_ts,
            )
        )
    except Exception:
        logger.exception("shadow prediction failed for request %s", request_id)


def predict_with_canary(
    app: FastAPI, features: pd.DataFrame
) -> tuple[ModelState, np.ndarray, bool]:
    """Pick the model for this request and predict with it.

    Returns the state that answered, its predictions, and whether a selected
    canary failed and production answered instead. A canary may cost accuracy;
    it may not cost availability.
    """
    current = app.state.current
    canary_state = getattr(app.state, "canary", None)
    fraction = getattr(app.state, "canary_fraction", None)
    rng = getattr(app.state, "canary_rng", random.random)

    if (
        canary_state is None
        or fraction is None
        or not canary.should_use_canary(fraction, rng)
    ):
        return current, current.model.predict(features), False

    try:
        return canary_state, canary_state.model.predict(features), False
    except Exception:
        logger.exception(
            "canary %s failed; falling back to production", canary_state.version
        )
        return current, current.model.predict(features), True


def run_rollback(app: FastAPI, *, trigger: str = "automatic") -> dict | None:
    """Run one rollback attempt and apply a success to this process's state."""
    state = app.state
    outcome = rollback.attempt(
        state.pool,
        state.store,
        model_name=state.settings.model_name,
        trigger=trigger,
        settings=state.settings,
    )
    if outcome is None:
        return None

    event = outcome["event"]
    if event["decision"] == "rolled_back":
        record = outcome["record"]
        state.current = ModelState(
            name=record.name,
            version=record.version,
            model=outcome["model"],
            reference_profile=record.reference_profile,
            reference_sample=record.reference_sample,
        )
        set_served_version(record.version)
        if getattr(state, "canary", None) is not None and state.canary.version in (
            event["from_version"],
            event["to_version"],
        ):
            state.canary = None
            state.canary_fraction = None
        if (
            getattr(state, "shadow", None) is not None
            and state.shadow.version == event["to_version"]
        ):
            state.shadow = None

    return event


def run_retraining(app: FastAPI, *, trigger: str = "automatic") -> dict | None:
    """Run one retraining attempt. Registration never changes serving state."""
    state = app.state
    return retraining.attempt(
        state.pool,
        state.store,
        model_name=state.settings.model_name,
        trigger=trigger,
        settings=state.settings,
    )


def run_capacity_plan(app: FastAPI) -> dict | None:
    """Build and persist one advisory capacity plan for the serving model."""
    state = app.state
    return scaling.plan_and_record(
        state.pool,
        model_name=state.settings.model_name,
        settings=state.settings,
    )


def run_after_cycle(app: FastAPI) -> None:
    """Post-cycle recovery: restore production, learn from the episode, plan capacity."""
    run_rollback(app, trigger="automatic")
    run_retraining(app, trigger="automatic")
    run_capacity_plan(app)


def require_token(request: Request) -> None:
    """Bearer-token guard for state-changing endpoints.

    Empty `KERN_API_TOKEN` disables the check; startup warns in that case.
    """
    token = request.app.state.settings.api_token
    if not token:
        return

    scheme, _, provided = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not secrets.compare_digest(provided, token):
        raise HTTPException(status_code=401, detail="missing or invalid bearer token")
