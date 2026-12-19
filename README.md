# Kern

[![CI](https://github.com/Dazzanova/Kern/actions/workflows/ci.yml/badge.svg)](https://github.com/Dazzanova/Kern/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Kern is a self-hosted model-serving and reliability platform for electricity-load forecasts.** It serves an XGBoost model through a FastAPI API, stores versioned artifacts and metadata, records inference telemetry, evaluates delayed outcomes, and provides controlled model rollout and recovery workflows.

The repository includes a React dashboard (TypeScript, Vite, Tailwind) at `/` with four views: **Overview** (service health, try-a-forecast with a live chart, recent incidents), a **rollout console** (registry, gated promote/shadow/canary/rollback actions with policy-rejection reasons), **Monitoring** (latency percentiles, accuracy, per-feature drift charts), and **Incidents**. The API remains available at `/docs`, and `/metrics` is scrape-ready for Prometheus.

> Kern is an experimental/development platform. The forecast dataset is real open grid data (see [Data](#data)); benchmark results are environment-specific observations, not production guarantees.

## What it does

- Predicts electrical load (MW) from a target timestamp, temperature, and humidity.
- Serves single and batch predictions, with optional shadow and canary routing.
- Registers immutable model artifacts with checksums, schemas, reference distributions, and holdout metrics.
- Captures request latency, predictions, and sampled features asynchronously.
- Compares predictions to actual load when delayed outcomes are submitted.
- Checks input quality and feature drift, creates/resolves incidents, and reports performance.
- Gates model promotion, can roll back after qualifying critical performance incidents, and can train new candidates from labeled traffic.
- Produces an advisory serving-capacity plan; it does not scale infrastructure itself.

## Architecture

```mermaid
flowchart TD
    Browser[Dashboard or API client] --> API[FastAPI application]
    API --> Features[Shared feature engineering]
    Features --> Route{Production or canary routing}
    Route --> Production[Production XGBoost model]
    Route --> Canary[Optional canary model]
    Production --> Response[Prediction response]
    Canary --> Response
    API --> Recorder[Bounded telemetry queue]
    Recorder --> Writer[Background database writer]
    Writer --> Postgres[(PostgreSQL)]
    API --> Shadow[Optional shadow prediction]
    Shadow --> ShadowWriter[Separate shadow writer]
    ShadowWriter --> Postgres
    API --> ObjectStore[(S3-compatible object store)]
    API --> Postgres
    Evaluator[Scheduled evaluator] --> Reports[Quality, drift, performance]
    Reports --> Incidents[Incident lifecycle]
    Incidents --> Actions[Guarded rollback, retraining, capacity plan]
    Actions --> Postgres
```

### Main components

- **FastAPI** handles predictions, management/report endpoints, and serves the static dashboard on the same origin.
- **Feature engineering** in `src/kern/data/features.py` is shared by training and inference, including UTC timestamp normalization and calendar-derived features.
- **PostgreSQL** stores registry metadata, assignments, request telemetry, delayed outcomes, monitoring checks, incidents, and action history. SQL migrations are under `migrations/`.
- **S3-compatible object storage** (MinIO in the local Compose stack) stores model artifact bytes. The registry stores the artifact key and SHA-256 digest; load verifies the digest and feature schema before deserialization.
- **Bounded background writers** decouple inference from telemetry persistence. Telemetry is best-effort: queue saturation or a failed write is counted/logged, and does not fail a prediction.
- **Evaluation runner** periodically computes reports and syncs incident state. A PostgreSQL advisory lock prevents overlapping evaluation cycles across replicas.

## Quick start

### Prerequisites

- Python 3.12 or later
- [`uv`](https://docs.astral.sh/uv/)
- Docker Engine with Docker Compose

From the repository root:

### Option A: the whole stack in one command

```
docker compose up --build
```

This starts PostgreSQL and MinIO, trains and registers the deterministic baseline in a one-shot init container, then serves the API. Nothing else to run.

### Option B: local development loop

```
uv sync
docker compose up -d postgres minio
cp .env.example .env
uv run python -m kern.training.train
uv run python scripts/register_baseline.py
uv run python -m uvicorn src.kern.serving.app:app --reload --port 8000
```

The dashboard ships as a built bundle; to work on it with hot reload, run the
backend above plus a second terminal:

```
cd frontend && npm install && npm run dev   # Vite proxies API paths to :8000
```

If your Docker installation only provides the legacy command, `docker-compose up -d` is equivalent. If `.env` is not present in your checkout, use the defaults from `src/kern/config.py` or create `.env` with the settings you need. Do not commit `.env` or put secrets in source control.

Open:

- Dashboard: <http://127.0.0.1:8000/>
- Interactive API docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>
- Readiness (database and object store): <http://127.0.0.1:8000/ready>

The dashboard sends a test forecast through `POST /predict`. To get meaningful MAE/RMSE and performance monitoring, submit actual load for a target timestamp that has a matching single-record forecast using the dashboard's outcome form or `POST /outcomes` in `/docs`.

### Run tests

```bash
uv run pytest
```

The full suite includes database-backed tests and expects the Compose services to be available. To run tests that do not need the database:

```bash
uv run pytest -m "not db"
```

## Serving and API

### Prediction request

`POST /predict` accepts a target timestamp, temperature, and relative humidity:

```json
{
  "timestamp": "2026-12-13T12:00:00Z",
  "temperature_c": 20,
  "humidity_pct": 50
}
```

The response includes a request ID, served model version, forecast in MW, and inference latency. A naive timestamp is interpreted as UTC.

`POST /predict/batch` accepts 1–256 records and returns predictions in input order. Batch telemetry is aggregate per request and has no single target timestamp, so batch forecasts are not used in the current delayed-outcome performance calculation.

### Endpoint reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Process health |
| `GET` | `/metrics` | Prometheus metrics: request counts and latency histograms by route, served model version |
| `GET` | `/ready` | Database and object-store readiness, plus active model version |
| `POST` | `/predict` | Single-record forecast |
| `POST` | `/predict/batch` | Batch forecast (1–256 records) |
| `GET` | `/models` | Registered model versions and stages |
| `GET` | `/models/{name}/{version}` | Model metadata, metrics, and feature schema |
| `POST` | `/models/{name}/{version}/promote` | Policy-checked promotion and in-process hot swap (`?force=true` overrides the gate) |
| `POST` | `/models/{name}/{version}/shadow` | Attach a candidate for shadow evaluation |
| `GET` / `DELETE` | `/shadow` | Inspect or detach shadow assignment |
| `GET` | `/shadow/report?window=24h` | Production/shadow agreement and paired outcome metrics |
| `POST` | `/models/{name}/{version}/canary?fraction=0.1` | Route a fraction of traffic to a candidate |
| `GET` / `DELETE` | `/canary` | Inspect or detach canary assignment |
| `GET` | `/canary/report?window=24h` | Served split, fallbacks, and paired metrics |
| `POST` | `/outcomes` | Insert/update actual load for forecast target timestamps |
| `GET` | `/telemetry/summary?window=1h` | Request/record totals and latency percentiles |
| `GET` | `/quality/report?window=1h` | Feature quality checks |
| `GET` | `/drift/report?window=1h` | PSI/KS checks against stored feature samples |
| `GET` | `/performance/report?window=24h` | MAE, RMSE, sample count, and outcome coverage |
| `GET` | `/incidents?status=open` | Incidents (`open`, `resolved`, or `all`) |
| `POST` | `/evaluate` | Run one evaluation cycle now |
| `POST` / `GET` | `/rollback`, `/rollbacks` | Trigger or inspect rollback decisions |
| `POST` / `GET` | `/retrain`, `/retrain/runs` | Trigger or inspect retraining attempts |
| `GET` | `/scaling/plan`, `/scaling/plans` | Inspect advisory capacity plans |

State-changing operations such as promotion, shadow/canary assignment, outcomes, rollback, retraining, and evaluation accept bearer-token authentication when configured. The dashboard's read-only views do not require the token; the outcome form prompts for it when needed.

## Observability and limits

- `GET /metrics` exposes Prometheus metrics: request counts and latency histograms per route template (dynamic paths like `/models/{name}/{version}` are aggregated by template, so labels cannot explode), plus a gauge showing the currently served model version. It updates on startup, promotion, and rollback.
- Set `KERN_LOG_JSON=true` for structured JSON logs (one object per line: timestamp, level, logger, message). Plain-text logging stays the default for local development.
- `KERN_RATE_LIMIT_RPS` (default `0`, disabled) applies an advisory in-process token bucket to `/predict` and `/predict/batch`; `KERN_RATE_LIMIT_BURST` (default `16`) is the allowed burst. Excess requests receive `429` with a `Retry-After` header. This protects one serving replica's inference — put real edge rate limiting in front of any public deployment.

## Model lifecycle and reliability behavior

### Registry and promotion

A model version records its artifact digest, schema, holdout metrics, and reference profile/sample. Promotion verifies that the artifact can be loaded and its schema matches the registry, then checks the candidate against production. By default, promotion requires a comparable holdout window, at least `KERN_PROMOTION_MIN_IMPROVEMENT` lower MAE (2% by default), and no open critical incident for that model. Blocked and successful decisions are persisted. `?force=true` overrides the policy gate but still records the decision.

Train and register a candidate without promoting it:

```bash
uv run python scripts/train_candidate.py --version candidate-1
```

### Shadow and canary

- **Shadow:** the candidate predicts on production requests, but its answer never reaches the client. Shadow predictions are written separately and can be compared later by request ID and shared outcomes.
- **Canary:** a fraction of individual requests is served by the candidate. Canary predictions are real served answers and are attributed to the candidate version. If candidate inference fails, Kern falls back to production and records the fallback.
- Shadow and canary assignments are mutually exclusive. Reports remain inconclusive until the configured paired-outcome sample thresholds are met (`KERN_SHADOW_MIN_SAMPLES` and `KERN_CANARY_MIN_SAMPLES`, both 20 by default).

### Monitoring, incidents, and recovery

The scheduled evaluator checks quality and drift over the last hour and performance over the last 24 hours. It opens or updates deduplicated incidents for actionable findings and resolves them only when that check had enough evidence to be evaluated; insufficient data does not count as healthy.

Automatic rollback is deliberately narrow: only an open critical performance incident first seen after the active version was promoted may trigger rollback. Kern loads and verifies the most recently promoted eligible archived version before swapping the in-memory production state. Quality and drift alone do not trigger rollback.

Automatic retraining can use sufficiently numerous, labeled historical forecasts after a critical performance incident. It registers a candidate, but never promotes or attaches it automatically. The promotion gate and shadow/canary workflows remain separate deployment controls.

Capacity planning aggregates completed request-count buckets, forecasts near-term demand, and stores a replica recommendation. It is advisory only; Kern does not call Compose, Kubernetes, or an external autoscaler.

## Configuration and security

Settings use the `KERN_` environment prefix and can be loaded from `.env`. Common settings include:

| Variable | Default | Purpose |
|---|---:|---|
| `KERN_DATABASE_URL` | `postgresql://kern:kern@localhost:5432/kern` | PostgreSQL connection |
| `KERN_S3_ENDPOINT` | `http://localhost:9000` | S3-compatible object store |
| `KERN_S3_BUCKET` | `kern-models` | Model bucket |
| `KERN_MODEL_NAME` | `load-forecast` | Model loaded at startup |
| `KERN_API_TOKEN` | empty | Bearer token for state-changing routes; empty disables auth and logs a warning |
| `KERN_EVALUATION_INTERVAL` | `300` seconds | Evaluation cadence; `0` disables scheduled evaluation |
| `KERN_FEATURE_SAMPLE_RATE` | `0.05` | Fraction of request events retaining feature snapshots |
| `KERN_TELEMETRY_SAMPLE_RATE` | `1.0` | Fraction of requests recorded |
| `KERN_RETENTION_DAYS` | `30` | Retention for eligible telemetry/check/history rows; `0` disables pruning |
| `KERN_PROMOTION_MIN_IMPROVEMENT` | `0.02` | Required relative holdout-MAE improvement |
| `KERN_ROLLBACK_ENABLED` | `true` | Enable automatic rollback checks |
| `KERN_RETRAIN_ENABLED` | `true` | Enable automatic retraining checks |
| `KERN_SCALING_ENABLED` | `true` | Enable advisory capacity planning |

For local development, create a long random token and put it in the ignored `.env` file:

```env
KERN_API_TOKEN=replace-with-a-private-random-value
```

Restart the server after changing environment settings. For example, generate a token with `openssl rand -hex 32`. Never commit tokens, `.env` files, or credentials. Do not expose this development setup directly to the public internet without production-grade authentication, TLS, network controls, and secret management.

## Data

The forecast dataset is real open data, rebuilt by one script with no credentials:

- **Load**: German national electricity consumption, ENTSO-E Transparency, redistributed by [Open Power System Data](https://open-power-system-data.org) (CC BY 4.0).
- **Weather**: Berlin temperature and relative humidity, ERA5 via the [Open-Meteo archive API](https://open-meteo.com/en/docs/historical-weather-api) (CC BY 4.0) — a documented simplification of national weather.

Split: `data/train.csv` = 2017-01-01 → 2018-12-31 (17,520 hourly rows, two full annual cycles); `data/test.csv` = 2019-Q1 (2,160 rows, temporal holdout). All timestamps are UTC. The baseline XGBoost model scores **MAE ≈ 4,493 MW / RMSE ≈ 5,287 MW** on the holdout — roughly 6% of mean national load, honest numbers for a compact feature set (the platform's subject is the reliability loop, not forecast skill). The absolute incident thresholds (`KERN_PERFORMANCE_MAE_WARN`/`FAIL`) are tuned to this scale; the relative promotion gate is dataset-independent.

To rebuild the dataset from source:

```
uv run python scripts/build_dataset.py
```

The test suite deliberately keeps using a small synthetic generator instead: hermetic, deterministic, and fast (see ADR 0013). The reasoning behind this dataset choice — and behind the registry, promotion gate, advisory lock, rate limiter, metrics labels, and more — is recorded in [ADR/README.md](ADR/README.md).

## Deployment

The platform deploys as the single Docker image CI builds. The reference
deployment — one Fly.io machine, managed Neon Postgres, Cloudflare R2 as the
S3-compatible registry store, bearer auth, rate limiting, JSON logs, and a
30-minute demo seeder — is documented step by step in
[docs/deployment.md](docs/deployment.md) and reasoned about in
[ADR 0015](ADR/0015-public-demo-deployment.md). Everything sits within the
free tiers of all three services.

## Benchmarks

Benchmarks are local experiments and their numbers depend on hardware, runtime, database state, and workload. Re-run them on the target environment before using results as performance claims.

### Batch serving benchmark

With the API running, execute:

```
uv run benchmarks/serving_perf.py
```

The same benchmark also runs on demand in CI: the **Benchmark** workflow (Actions tab → Benchmark → Run workflow, plus a weekly schedule) starts the compose stack, trains and registers the baseline, serves the API, runs this script, and uploads `benchmarks/results.json` as an artifact — so published numbers always carry their environment metadata.

The script tests batch sizes 1, 8, 32, 64, and 256 with concurrency 4, using 10,000 records, 50 warm-up requests, and 3 repetitions. It reports request latency percentiles, throughput, and error rate. The saved result file is ignored by Git because it is regenerated by the script.

### Reliability benchmark

The fault-injection benchmark exercises the public API and measures incident detection/recovery for input quality corruption, feature drift, and deliberately incorrect outcomes. Run only against a development database: `--reset` truncates benchmark-owned telemetry and incident tables.

Start Kern with a short evaluation interval, full feature sampling, and automatic rollback/retraining disabled so the benchmark controls the scenario:

```bash
KERN_EVALUATION_INTERVAL=5 \
KERN_FEATURE_SAMPLE_RATE=1.0 \
KERN_ROLLBACK_ENABLED=false \
KERN_RETRAIN_ENABLED=false \
uv run python -m uvicorn src.kern.serving.app:app
```

In another terminal:

```bash
uv run benchmarks/reliability.py \
  --reset \
  --database-url postgresql://kern:kern@localhost:5432/kern
```

`--reset` is destructive to benchmark-owned tables and must not be used against production data. The script refuses to run when shadow or canary assignments are attached. Results are written to an ignored JSON file. Detection/recovery times from a single run are observations, not service-level guarantees; repeat runs and report the workload and environment when publishing figures.

## Repository layout

```text
src/kern/             API, configuration, feature engineering, model ops, reports
src/kern/serving/      FastAPI app and route handlers
src/kern/web/          Static dashboard (HTML, CSS, JavaScript)
src/kern/storage/      PostgreSQL migrations/pool and S3-compatible object store access
migrations/            Ordered PostgreSQL schema migrations
scripts/               Baseline registration, candidate training, and maintenance tasks
benchmarks/            Serving and reliability benchmark harnesses
tests/                 Unit and integration tests
```

## Development notes

- The root URL `/` is the dashboard; use `/docs` to explore the HTTP API. Kern does not currently implement OpenAI-compatible `/v1/models`.
- Batch predictions have aggregate telemetry and no single target timestamp; use `/predict` when measuring forecast accuracy against one actual outcome.
- Feature drift is a signal that inputs changed, not proof that model quality degraded. Performance reports require matching actual outcomes.
- Automatic rollout and recovery policies are intentionally bounded and auditable; generated candidates are not silently promoted.
