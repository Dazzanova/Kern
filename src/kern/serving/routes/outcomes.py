"""Delayed-outcome ingestion for forecast evaluation."""

import math
from datetime import UTC

from fastapi import APIRouter, Depends, HTTPException, Request

from kern.serving.runtime import require_token
from kern.serving.schemas import OutcomeRequest

router = APIRouter()


@router.post("/outcomes", dependencies=[Depends(require_token)])
def ingest_outcomes(payload: OutcomeRequest, request: Request):
    state = request.app.state
    model_name = state.settings.model_name
    inserted = 0
    updated = 0

    # Validated here rather than with a field constraint: a NaN/Infinity value
    # makes the 422 body itself unserialisable, so the check must produce a
    # string detail instead of an echo of the offending input.
    if not all(math.isfinite(item.actual_mw) for item in payload.observations):
        raise HTTPException(
            status_code=422, detail="actual_mw must be a finite number"
        )

    with state.pool.connection() as conn, conn.cursor() as cursor:
        for observation in payload.observations:
            target_ts = observation.target_ts
            if target_ts.tzinfo is None:
                target_ts = target_ts.replace(tzinfo=UTC)
            row = cursor.execute(
                """
                INSERT INTO observed_outcomes (model_name, target_ts, actual_mw)
                VALUES (%s, %s, %s)
                ON CONFLICT (model_name, target_ts)
                DO UPDATE SET actual_mw = EXCLUDED.actual_mw, observed_at = now()
                RETURNING (xmax = 0) AS inserted
                """,
                (model_name, target_ts, observation.actual_mw),
            ).fetchone()
            if row[0]:
                inserted += 1
            else:
                updated += 1

    return {
        "model_name": model_name,
        "inserted": inserted,
        "updated": updated,
    }
