"""Route modules, each owning one slice of the API surface."""

from kern.serving import metrics
from kern.serving.routes import (
    canary,
    dashboard,
    health,
    models,
    monitoring,
    ops,
    outcomes,
    predict,
    shadow,
)

# Included by app.py in this order; routes across modules never conflict.
all_routers = [
    dashboard.router,
    health.router,
    predict.router,
    models.router,
    shadow.router,
    canary.router,
    outcomes.router,
    monitoring.router,
    ops.router,
    metrics.router,
]
