"""Shadow deployment: attach, inspect, detach, and compare."""

from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException, Request

from kern import canary, shadow
from kern.registry import (
    ModelNotFound,
    RegistryError,
    get_production,
    load_version,
)
from kern.serving.runtime import ModelState, require_token
from kern.windows import parse_window

router = APIRouter()


@router.post("/models/{name}/{version}/shadow", dependencies=[Depends(require_token)])
def attach_shadow(name: str, version: str, request: Request):
    state = request.app.state
    production = get_production(state.pool, name)
    if production is None:
        raise HTTPException(status_code=404, detail=f"no production version for {name}")
    if production.version == version:
        raise HTTPException(
            status_code=409, detail="the production version cannot shadow itself"
        )

    try:
        model, record = load_version(state.pool, state.store, name, version)
    except ModelNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RegistryError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    if record.feature_schema != production.feature_schema:
        raise HTTPException(
            status_code=409,
            detail="shadow feature schema differs from production; it cannot be evaluated",
        )

    canary_cleared = canary.detach(state.pool, name)
    if canary_cleared or getattr(state, "canary", None) is not None:
        state.canary = None
        state.canary_fraction = None

    assignment = shadow.attach(state.pool, model_name=name, version=version)
    state.shadow = ModelState(
        name=record.name,
        version=record.version,
        model=model,
        reference_profile=record.reference_profile,
        reference_sample=record.reference_sample,
    )
    return {
        "model_name": name,
        "shadow_version": record.version,
        "attached_at": assignment["attached_at"].isoformat(),
        "canary_cleared": canary_cleared,
    }


@router.delete("/shadow", dependencies=[Depends(require_token)])
def detach_shadow(request: Request):
    name = request.app.state.settings.model_name
    cleared = shadow.detach(request.app.state.pool, name)
    request.app.state.shadow = None
    return {"model_name": name, "cleared": cleared}


@router.get("/shadow")
def get_shadow(request: Request):
    name = request.app.state.settings.model_name
    return {
        "model_name": name,
        "shadow_version": shadow.get_assignment(request.app.state.pool, name),
    }


@router.get("/shadow/report")
def shadow_report(request: Request, window: str = "24h"):
    try:
        delta = parse_window(window)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    state = request.app.state
    production = get_production(state.pool, state.settings.model_name)
    return shadow.build_report(
        state.pool,
        model_name=state.settings.model_name,
        shadow_version=shadow.get_assignment(state.pool, state.settings.model_name),
        production_version=production.version if production else None,
        window=window,
        since=datetime.now(UTC) - delta,
        min_samples=state.settings.shadow_min_samples,
    )
