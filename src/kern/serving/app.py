"""FastAPI application: the composition root of the Kern serving platform.

Wires startup (database, object store, model state, telemetry, evaluator),
mounts the route modules, and re-exports the runtime helpers so
`kern.serving.app` stays the single stable import surface for uvicorn,
tests, and tooling.
"""

import logging
import random
from contextlib import asynccontextmanager

from fastapi import FastAPI

from kern import evaluation, shadow
from kern.config import get_settings
from kern.logging_config import configure_logging
from kern.registry import load_production
from kern.serving import metrics
from kern.serving.routes import all_routers
from kern.serving.runtime import (
    ModelState,
    load_canary,
    load_shadow,
    run_after_cycle,
)
from kern.storage.db import apply_migrations, create_pool
from kern.storage.objects import ObjectStore
from kern.telemetry import TelemetryRecorder, TelemetryWriter

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_json)
    pool = None
    runner = None
    try:
        pool = create_pool(settings.database_url)
        apply_migrations(pool)

        store = ObjectStore(settings)
        store.ensure_bucket()

        model, record = load_production(pool, store, settings.model_name)
        recorder = TelemetryRecorder(
            queue_size=settings.telemetry_queue_size,
            request_sample_rate=settings.telemetry_sample_rate,
            feature_sample_rate=settings.feature_sample_rate,
        )
        writer = TelemetryWriter(pool, recorder)

        app.state.settings = settings
        app.state.pool = pool
        app.state.store = store
        app.state.current = ModelState(
            name=record.name,
            version=record.version,
            model=model,
            reference_profile=record.reference_profile,
            reference_sample=record.reference_sample,
        )
        app.state.recorder = recorder
        app.state.writer = writer
        metrics.set_served_version(record.version)
        app.state.shadow = load_shadow(pool, store, settings.model_name, record)
        canary_state, canary_fraction = load_canary(
            pool, store, settings.model_name, record
        )
        if canary_state is not None and app.state.shadow is not None:
            logger.warning(
                "shadow and canary are both assigned; keeping the canary"
            )
            try:
                shadow.detach(pool, settings.model_name)
            except Exception:
                logger.exception("failed to clear the stray shadow assignment")
            app.state.shadow = None
        app.state.canary = canary_state
        app.state.canary_fraction = canary_fraction
        app.state.canary_rng = random.random
        shadow_recorder = shadow.ShadowRecorder(
            queue_size=settings.telemetry_queue_size
        )
        shadow_writer = shadow.ShadowWriter(pool, shadow_recorder)
        app.state.shadow_recorder = shadow_recorder
        app.state.shadow_writer = shadow_writer
        app.state.last_retention = None
        writer.start()
        shadow_writer.start()

        if settings.evaluation_interval > 0:
            runner = evaluation.EvaluationRunner(
                app, after_cycle=lambda: run_after_cycle(app)
            )
            runner.start()

        if not settings.api_token:
            logger.warning(
                "KERN_API_TOKEN is unset: /models/*/promote, /models/*/shadow, "
                "/models/*/canary, and /outcomes are unauthenticated; set it "
                "before exposing this service"
            )
    except Exception as error:
        if pool is not None:
            pool.close()
        raise RuntimeError(
            "Kern failed to start. Run `docker compose up -d` (or "
            "`docker-compose up -d`) so the init job registers the baseline, "
            "then retry."
        ) from error

    try:
        yield
    finally:
        if runner is not None:
            runner.stop()
        writer.stop()
        shadow_writer.stop()
        pool.close()


app = FastAPI(
    title="Kern",
    version="0.1.0",
    lifespan=lifespan,
)

for router in all_routers:
    app.include_router(router)

metrics.instrument(app)
