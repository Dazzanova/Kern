"""SPA serving tests: shell, hashed assets, traversal guard, route priority.

No database and no lifespan: static routes never touch app.state, so these
run in the fast suite. They skip when frontend/dist is absent (the dashboard
is a build artifact — run `npm run build` inside frontend/ first).
"""

from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from kern.serving.app import app
from kern.serving.routes.dashboard import asset

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

pytestmark = pytest.mark.skipif(
    not (DIST / "index.html").is_file(), reason="frontend/dist not built"
)


def test_index_serves_the_spa_shell():
    client = TestClient(app)

    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert '<div id="root">' in response.text


def test_hashed_assets_are_served_with_correct_media_type():
    client = TestClient(app)
    bundle = next((DIST / "assets").glob("*.js"))

    response = client.get(f"/assets/{bundle.name}")

    assert response.status_code == 200
    assert "javascript" in response.headers["content-type"]
    assert len(response.content) > 1000


def test_missing_asset_is_a_404():
    client = TestClient(app)

    assert client.get("/assets/nope.js").status_code == 404


def test_client_side_routes_fall_back_to_the_shell():
    client = TestClient(app)

    response = client.get("/rollout")

    assert response.status_code == 200
    assert '<div id="root">' in response.text


def test_api_routes_win_over_the_catch_all():
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert client.get("/health").json() == {"status": "ok"}


def test_path_traversal_is_rejected():
    client = TestClient(app)

    # Encoded traversal: the guard must refuse to resolve outside the build.
    response = client.get("/assets/..%2f..%2fetc%2fpasswd")

    assert response.status_code == 404

    with pytest.raises(HTTPException):
        asset("../../etc/passwd")
