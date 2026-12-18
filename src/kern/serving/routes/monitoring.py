"""Read-only monitoring: telemetry, quality, drift, performance, incidents."""

from datetime import UTC, datetime

from fastapi import APIRouter, HTTPException, Request

from kern import reports
from kern.telemetry import summarize
from kern.windows import parse_window

router = APIRouter()


@router.get("/performance/report")
def performance_report(request: Request, window: str = "24h"):
    try:
        delta = parse_window(window)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return reports.performance_report(
        request.app.state.pool,
        request.app.state.current,
        window=window,
        since=datetime.now(UTC) - delta,
    )


@router.get("/drift/report")
def drift_report(request: Request, window: str = "1h"):
    try:
        delta = parse_window(window)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    state = request.app.state
    return reports.drift_report(
        state.pool,
        state.current,
        window=window,
        since=datetime.now(UTC) - delta,
        min_samples=state.settings.drift_min_samples,
    )


@router.get("/incidents")
def list_incidents(request: Request, status: str = "open", limit: int = 100):
    if status not in ("open", "resolved", "all"):
        raise HTTPException(
            status_code=400, detail="status must be open, resolved, or all"
        )
    if not 1 <= limit <= 500:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 500")

    with request.app.state.pool.connection() as conn:
        rows = conn.execute(
            "SELECT id, dedupe_key, model_name, model_version, kind, subject, "
            "severity, status, summary, details, first_seen, last_seen, resolved_at "
            "FROM incidents WHERE (%s = 'all' OR status = %s) "
            "ORDER BY last_seen DESC LIMIT %s",
            (status, status, limit),
        ).fetchall()

    return {
        "incidents": [
            {
                "id": row[0],
                "dedupe_key": row[1],
                "model_name": row[2],
                "model_version": row[3],
                "kind": row[4],
                "subject": row[5],
                "severity": row[6],
                "status": row[7],
                "summary": row[8],
                "details": row[9],
                "first_seen": row[10].isoformat(),
                "last_seen": row[11].isoformat(),
                "resolved_at": row[12].isoformat() if row[12] else None,
            }
            for row in rows
        ]
    }


@router.get("/telemetry/summary")
def telemetry_summary(request: Request, window: str = "1h"):
    try:
        delta = parse_window(window)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    since = datetime.now(UTC) - delta
    state = request.app.state
    return summarize(
        state.pool,
        since=since,
        dropped_events=state.recorder.dropped,
        failed_events=state.writer.failed,
        last_flush_at=state.writer.last_flush_at,
    )


@router.get("/quality/report")
def quality_report(request: Request, window: str = "1h"):
    try:
        delta = parse_window(window)
    except (ValueError, OverflowError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return reports.quality_report(
        request.app.state.pool,
        request.app.state.current,
        window=window,
        since=datetime.now(UTC) - delta,
    )
