"""Metrics endpoint and served-version gauge, without app startup.

Uses TestClient without a lifespan context, so these run in the fast
database-free suite: /metrics and /health never touch app.state.
"""

from fastapi.testclient import TestClient
from prometheus_client import generate_latest

from kern.serving.app import app
from kern.serving.metrics import set_served_version


def test_metrics_endpoint_counts_requests():
    client = TestClient(app)

    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "kern_http_requests_total" in response.text
    assert "kern_http_request_duration_seconds" in response.text

    before = response.text
    client.get("/health")
    after = client.get("/metrics").text
    assert after != before
    assert 'path="/health"' in after


def test_metrics_labels_the_spa_fallback_template():
    client = TestClient(app)

    # Client-side routes hit the catch-all; the label is the route template,
    # never the raw path (ADR 0009).
    response = client.get("/definitely-not-a-route")
    assert response.status_code == 200

    body = client.get("/metrics").text
    assert 'path="/{spa_path:path}"' in body
    assert 'status="200"' in body


def test_served_version_gauge_swaps():
    set_served_version("metrics-test-v1")
    assert 'kern_served_model_info{version="metrics-test-v1"} 1' in generate_latest().decode()

    set_served_version("metrics-test-v2")
    body = generate_latest().decode()
    assert 'kern_served_model_info{version="metrics-test-v2"} 1' in body
    assert 'version="metrics-test-v1"' not in body
