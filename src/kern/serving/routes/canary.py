"""Canary deployment: attach, inspect, detach, and report."""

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


@router.post("/models/{name}/{version}/canary", dependencies=[Depends(require_token)])
def attach_canary(name: str, version: str, request: Request, fraction: float):
    if not 0 < fraction < 1:
        raise HTTPException(
            status_code=400,
            detail=(
                "fraction must be strictly between 0 and 1; serving everything "
                "is a promotion, serving nothing is a detach"
            ),
        )

    state = request.app.state
    production = get_production(state.pool, name)
    if production is None:
        raise HTTPException(status_code=404, detail=f"no production version for {name}")
    if production.version == version:
        raise HTTPException(
            status_code=409, detail="the production version cannot canary itself"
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
            detail="canary feature schema differs from production; it cannot be served",
        )

    shadow_cleared = shadow.detach(state.pool, name)
    if shadow_cleared or getattr(state, "shadow", None) is not None:
        state.shadow = None

    assignment = canary.attach(
        state.pool, model_name=name, version=version, fraction=fraction
    )
    state.canary = ModelState(
        name=record.name,
        version=record.version,
        model=model,
        reference_profile=record.reference_profile,
        reference_sample=record.reference_sample,
    )
    state.canary_fraction = fraction
    return {
        "model_name": name,
        "canary_version": record.version,
        "fraction": assignment["fraction"],
        "attached_at": assignment["attached_at"].isoformat(),
        "shadow_cleared": shadow_cleared,
    }


@router.delete("/canary", dependencies=[Depends(require_token)])
def detach_canary(request: Request):
    state = request.app.state
    name = state.settings.model_name
    cleared = canary.detach(state.pool, name)
    state.canary = None
    state.canary_fraction = None
    return {"model_name": name, "cleared": cleared}


@router.get("/canary")
def get_canary(request: Request):
    state = request.app.state
    name = state.settings.model_name
    assignment = canary.get_assignment(state.pool, name)
    return {
        "model_name": name,
        "canary_version": assignment["version"] if assignment else None,
        "fraction": assignment["fraction"] if assignment else None,
        "attached_at": (
            assignment["attached_at"].isoformat() if assignment else None
        ),
    }


@router.get("/canary/report")
def canary_report(request: Request, window: str = "24h"):
    try:
        delta = parse_window(window)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    state = request.app.state
    name = state.settings.model_name
    production = get_production(state.pool, name)
    assignment = canary.get_assignment(state.pool, name)
    return canary.build_report(
        state.pool,
        model_name=name,
        canary_version=assignment["version"] if assignment else None,
        production_version=production.version if production else None,
        fraction=assignment["fraction"] if assignment else None,
        window=window,
        since=datetime.now(UTC) - delta,
        min_samples=state.settings.canary_min_samples,
    )
