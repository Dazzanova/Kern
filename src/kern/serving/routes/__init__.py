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
# dashboard.router stays LAST: it ends in a catch-all SPA fallback, so every
# real API route must be registered before it.
all_routers = [
    health.router,
    predict.router,
    models.router,
    shadow.router,
    canary.router,
    outcomes.router,
    monitoring.router,
    ops.router,
    metrics.router,
    dashboard.router,
]
