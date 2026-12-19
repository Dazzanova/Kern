"""Serve the built React dashboard from frontend/dist.

The SPA is served at `/` with a catch-all fallback so client-side routes
resolve on a hard refresh. Registration order is everything: this router is
included last (see routes/__init__.py), so real API routes — /predict,
/models, /metrics, /docs — always match before the catch-all can.

In development, run `npm run dev` inside frontend/ instead: Vite serves the
app with hot reload and proxies the API paths to localhost:8000.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from kern.config import get_settings

router = APIRouter()

_INDEX = "index.html"

# Vite emits content-type-mapped files with these suffixes; unknown suffixes
# fall back to octet-stream, which the browser downloads rather than executes.
_MEDIA_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".svg": "image/svg+xml",
    ".html": "text/html",
    ".json": "application/json",
    ".woff2": "font/woff2",
}


def _static_root() -> Path:
    """The built SPA directory: KERN_STATIC_DIR override, else repo layout."""
    override = get_settings().static_dir
    if override:
        return Path(override)
    # frontend/dist relative to the repo root: parents[4] climbs from
    # src/kern/serving/routes/dashboard.py to the repository checkout.
    return Path(__file__).resolve().parents[4] / "frontend" / "dist"


@router.get("/", include_in_schema=False)
def index():
    return FileResponse(_static_root() / _INDEX, media_type="text/html")


@router.get("/assets/{asset_path:path}", include_in_schema=False)
def asset(asset_path: str):
    root = _static_root().resolve()
    target = (root / "assets" / asset_path).resolve()
    # Path-traversal guard: resolve()d targets must stay inside the build.
    if root not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="no such asset")
    media_type = _MEDIA_TYPES.get(target.suffix, "application/octet-stream")
    return FileResponse(target, media_type=media_type)


@router.get("/{spa_path:path}", include_in_schema=False)
def spa_fallback(spa_path: str):
    # Client-side routes (/rollout, /monitoring, /incidents) reload to the
    # shell; the router takes over from there.
    return FileResponse(_static_root() / _INDEX, media_type="text/html")
