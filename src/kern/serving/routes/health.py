"""Process and dependency readiness."""

import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()

logger = logging.getLogger(__name__)


@router.get("/health")
def health():
    return {"status": "ok"}


@router.get("/ready")
def ready(request: Request):
    state = request.app.state

    database = True
    try:
        with state.pool.connection() as conn:
            conn.execute("SELECT 1")
    except Exception:
        logger.exception("readiness check failed: database unavailable")
        database = False

    object_store = True
    try:
        state.store.ensure_bucket()
    except Exception:
        logger.exception("readiness check failed: object store unavailable")
        object_store = False

    body = {
        "ready": database and object_store,
        "model_version": state.current.version,
        "database": database,
        "object_store": object_store,
    }
    if not body["ready"]:
        return JSONResponse(status_code=503, content=body)
    return body
