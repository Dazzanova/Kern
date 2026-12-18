"""Model registry views and the guarded promotion endpoint."""

import logging

from fastapi import APIRouter, Depends, HTTPException, Request

from kern import canary, policy, shadow
from kern.registry import (
    ModelNotFound,
    RegistryError,
    get_production,
    get_version,
    list_versions,
    load_version,
    promote,
)
from kern.serving.metrics import set_served_version
from kern.serving.runtime import ModelState, require_token

router = APIRouter()

logger = logging.getLogger(__name__)


@router.get("/models")
def models(request: Request):
    versions = list_versions(request.app.state.pool)
    return {
        "versions": [
            {
                "id": record.id,
                "name": record.name,
                "version": record.version,
                "stage": record.stage,
                "metrics": record.metrics,
                "created_at": record.created_at.isoformat(),
                "promoted_at": record.promoted_at.isoformat() if record.promoted_at else None,
            }
            for record in versions
        ]
    }


@router.get("/models/{name}/{version}")
def model_detail(name: str, version: str, request: Request):
    try:
        record = get_version(request.app.state.pool, name, version)
    except ModelNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    return {
        "id": record.id,
        "name": record.name,
        "version": record.version,
        "stage": record.stage,
        "artifact_key": record.artifact_key,
        "artifact_sha256": record.artifact_sha256,
        "metrics": record.metrics,
        "feature_schema": record.feature_schema,
        "reference_profile": record.reference_profile,
        "created_at": record.created_at.isoformat(),
        "promoted_at": record.promoted_at.isoformat() if record.promoted_at else None,
    }


@router.post("/models/{name}/{version}/promote", dependencies=[Depends(require_token)])
def promote_model(name: str, version: str, request: Request, force: bool = False):
    state = request.app.state

    # Load first: a version that cannot be verified is never promoted, so the
    # database cannot claim to serve something this process could not run.
    try:
        model, candidate = load_version(state.pool, state.store, name, version)
    except ModelNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except RegistryError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error

    production = get_production(state.pool, name)

    if production is not None and production.version == version:
        decision = policy.Decision(
            allowed=True,
            reasons=["already the production version"],
            details={"version": version},
        )
    else:
        decision = policy.evaluate_promotion(
            candidate=candidate,
            production=production,
            open_critical=policy.open_critical_incidents(state.pool, name),
            margin=state.settings.promotion_min_improvement,
        )

        if not decision.allowed and not force:
            policy.record_decision(
                state.pool,
                model_name=name,
                version=version,
                production_version=production.version if production else None,
                decision="blocked",
                reasons=decision.reasons,
                metrics=candidate.metrics,
            )
            raise HTTPException(
                status_code=409,
                detail={
                    "message": "promotion blocked by policy",
                    "reasons": decision.reasons,
                    "metrics": candidate.metrics,
                    "production_version": production.version if production else None,
                },
            )

    try:
        promoted = promote(state.pool, name=name, version=version)
    except ModelNotFound as error:
        raise HTTPException(status_code=404, detail=str(error)) from error

    try:
        state.current = ModelState(
            name=promoted.name,
            version=promoted.version,
            model=model,
            reference_profile=promoted.reference_profile,
            reference_sample=promoted.reference_sample,
        )
        set_served_version(promoted.version)
    except Exception:
        # The commit already happened; the database is the source of truth and the
        # next restart converges. Surface the failure rather than pretend success.
        logger.exception("promoted %s %s but failed to swap in-memory state", name, version)
        raise HTTPException(
            status_code=500,
            detail=f"{name} {version} promoted in the registry but not loaded into this process",
        ) from None

    if state.shadow is not None and state.shadow.version == promoted.version:
        state.shadow = None
        try:
            shadow.detach(state.pool, name)
        except Exception:
            # The row is stale but harmless: startup clears a self-assignment.
            logger.exception("failed to clear shadow assignment for %s %s", name, version)

    if state.canary is not None and state.canary.version == promoted.version:
        state.canary = None
        state.canary_fraction = None
        try:
            canary.detach(state.pool, name)
        except Exception:
            # The row is stale but harmless: startup clears a self-assignment.
            logger.exception("failed to clear canary assignment for %s %s", name, version)

    recorded = "forced" if force and not decision.allowed else "allowed"
    policy.record_decision(
        state.pool,
        model_name=name,
        version=version,
        production_version=production.version if production else None,
        decision=recorded,
        reasons=decision.reasons,
        metrics=candidate.metrics,
    )

    return {
        "name": promoted.name,
        "version": promoted.version,
        "stage": promoted.stage,
        "decision": recorded,
        "reasons": decision.reasons,
        "promoted_at": promoted.promoted_at.isoformat() if promoted.promoted_at else None,
    }
