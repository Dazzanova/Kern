"""Operational endpoints: evaluation, rollback, retraining, capacity planning."""

from fastapi import APIRouter, Depends, HTTPException, Request

from kern import evaluation, retraining, rollback, scaling
from kern.serving.runtime import (
    require_token,
    run_capacity_plan,
    run_retraining,
    run_rollback,
)

router = APIRouter()


@router.post("/evaluate", dependencies=[Depends(require_token)])
def evaluate_now(request: Request):
    result = evaluation.run_scheduled(request.app)
    result["rollback"] = run_rollback(request.app, trigger="automatic")
    result["retraining"] = run_retraining(request.app, trigger="automatic")
    result["scaling"] = run_capacity_plan(request.app)
    return result


@router.post("/rollback", dependencies=[Depends(require_token)])
def rollback_now(request: Request):
    event = run_rollback(request.app, trigger="manual")
    if event is None:
        raise HTTPException(
            status_code=409, detail="no production version to roll back"
        )
    if event["decision"] == "refused":
        raise HTTPException(
            status_code=409,
            detail={
                "message": "rollback refused",
                "reasons": event["reasons"],
                "event_id": event["id"],
            },
        )
    return event


@router.get("/rollbacks")
def list_rollbacks(request: Request, limit: int = 20):
    state = request.app.state
    return {
        "model_name": state.settings.model_name,
        "rollbacks": rollback.list_events(
            state.pool,
            state.settings.model_name,
            limit=max(1, min(limit, 100)),
        ),
    }


@router.post("/retrain", dependencies=[Depends(require_token)])
def retrain_now(request: Request):
    event = run_retraining(request.app, trigger="manual")
    if event is None:
        raise HTTPException(
            status_code=409, detail="no production version to retrain against"
        )
    if event["decision"] in ("skipped", "failed"):
        raise HTTPException(
            status_code=409 if event["decision"] == "skipped" else 500,
            detail={
                "message": f"retraining {event['decision']}",
                "reasons": event["reasons"],
                "event_id": event["id"],
            },
        )
    return event


@router.get("/retrain/runs")
def list_retraining_runs(request: Request, limit: int = 20):
    state = request.app.state
    return {
        "model_name": state.settings.model_name,
        "runs": retraining.list_runs(
            state.pool,
            state.settings.model_name,
            limit=max(1, min(limit, 100)),
        ),
    }


@router.get("/scaling/plan")
def latest_scaling_plan(request: Request):
    state = request.app.state
    plan = scaling.latest_plan(state.pool, state.settings.model_name)
    if plan is None:
        raise HTTPException(status_code=404, detail="no capacity plan yet")
    return plan


@router.get("/scaling/plans")
def list_scaling_plans(request: Request, limit: int = 20):
    state = request.app.state
    return {
        "model_name": state.settings.model_name,
        "plans": scaling.list_plans(
            state.pool,
            state.settings.model_name,
            limit=max(1, min(limit, 100)),
        ),
    }
