"""Static dashboard routes."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()

WEB_DIR = Path(__file__).resolve().parents[2] / "web"


@router.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(WEB_DIR / "index.html")


@router.get("/app.css", include_in_schema=False)
def dashboard_styles():
    return FileResponse(WEB_DIR / "app.css", media_type="text/css")


@router.get("/app.js", include_in_schema=False)
def dashboard_script():
    return FileResponse(WEB_DIR / "app.js", media_type="text/javascript")
