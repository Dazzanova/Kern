# Architecture Decision Records

Short, immutable records of the decisions that shaped Kern: the context at
the time, the choice made, and what it costs. New records are added, never
rewritten — a superseded record is marked as such and linked to its
replacement.

| # | Decision | One-line why |
|---|---|---|
| [0001](0001-content-addressed-model-registry.md) | Content-addressed, immutable model registry | Artifact identity = SHA-256, not a mutable pointer |
| [0002](0002-gated-promotion.md) | Promotion requires a measured win and a clean slate | Deployments earn their way to production |
| [0003](0003-best-effort-telemetry.md) | Telemetry is best-effort with bounded queues | A prediction must never fail because monitoring did |
| [0004](0004-single-evaluator-advisory-lock.md) | One evaluator per database, guarded by an advisory lock | Replicas must not double-write incidents |
| [0005](0005-frozen-model-state.md) | Frozen model state swapped wholesale | No locks on the read path |
| [0006](0006-shadow-vs-canary.md) | Shadow mirrors, canary splits traffic; never both | Two rollout modes with different risk profiles |
| [0007](0007-canary-fallback.md) | A failing canary falls back to production | Availability beats accuracy during a rollout |
| [0008](0008-absolute-and-relative-thresholds.md) | Relative promotion gate, absolute incident thresholds | One is portable, the other must be tuned per grid |
| [0009](0009-metrics-route-template-labels.md) | Prometheus labels use route templates | Unbounded label cardinality is a production outage |
| [0010](0010-advisory-in-process-rate-limit.md) | Advisory in-process token bucket on predictions | Protect inference; the edge is the real boundary |
| [0011](0011-json-logging-flag.md) | JSON logging behind a flag, installed idempotently | Two audiences; restarts must not stack handlers |
| [0012](0012-ci-runs-compose.md) | CI tests the same compose stack as developers | One stack, one set of failure modes |
| [0013](0013-real-open-dataset.md) | Real open grid + weather data; tests stay synthetic | Honest numbers, hermetic tests |
| [0014](0014-react-spa-dashboard.md) | React SPA (Vite + TS), served by the API, registered last | Real toolchain, one origin, no second service |
| [0015](0015-public-demo-deployment.md) | Public demo on Fly.io with Neon + R2, seeded by cron | Managed stores, hardened endpoint, $0 |

To add a record: copy the nearest one, bump the number, keep it short.
