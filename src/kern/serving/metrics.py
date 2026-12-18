"""Prometheus observability: RED metrics per route and a served-version gauge.

`instrument(app)` installs an HTTP middleware that counts and times every
request by its route template (never the raw path, so dynamic segments such
as `/models/{name}/{version}` cannot explode label cardinality). The router
exposes `/metrics` in the standard text exposition format.
"""

import logging
from time import perf_counter

from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

logger = logging.getLogger(__name__)

HTTP_REQUESTS = Counter(
    "kern_http_requests_total",
    "HTTP requests handled, by route template and status code",
    ["path", "status"],
)

HTTP_DURATION = Histogram(
    "kern_http_request_duration_seconds",
    "HTTP request duration in seconds, by route template",
    ["path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

SERVED_MODEL = Gauge(
    "kern_served_model_info",
    "The currently served model version; the active version reads 1",
    ["version"],
)

# Tracked so set_served_version can drop stale labels with public API calls.
_active_versions: set[str] = set()

router = APIRouter()


def set_served_version(version: str) -> None:
    """Record the served version; previous versions stop reporting 1."""
    for stale in _active_versions - {version}:
        SERVED_MODEL.remove(stale)
    _active_versions.clear()
    _active_versions.add(version)
    SERVED_MODEL.labels(version).set(1)


def _template(request: Request) -> str:
    """The matched route's path template, or 'unmatched' outside a route."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


def instrument(app: FastAPI) -> None:
    """Attach request counting and timing to the application."""

    @app.middleware("http")
    async def observe_http(request: Request, call_next):
        start = perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            HTTP_REQUESTS.labels(_template(request), "500").inc()
            raise
        HTTP_REQUESTS.labels(_template(request), str(response.status_code)).inc()
        HTTP_DURATION.labels(_template(request)).observe(perf_counter() - start)
        return response


@router.get("/metrics", include_in_schema=False)
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
