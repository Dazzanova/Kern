# ADR 0012: CI tests the same compose stack as developers

- Status: Accepted
- Scope: `.github/workflows/ci.yml`

## Context

The integration suite (140 DB-marked tests) needs PostgreSQL and MinIO.
GitHub Actions offers ergonomic `services:` containers — but they cannot
override an image's entrypoint, and the image choices are external risks:
the first CI run failed at "Initialize containers" because `bitnami/minio`
had been deleted from Docker Hub (Bitnami's 2025 free-catalog shutdown), a
dependency this repo never controlled.

## Decision

The integration job starts `docker compose up -d --wait postgres minio` —
the *same* compose file, images, credentials, and healthchecks as local
development. `--wait` makes an unhealthy container fail the job loudly
instead of hanging. The one-command demo stack and CI share one source of
truth.

## Consequences

- A failure in CI reproduces in local development by construction, and vice
  versa — "works on my machine" is eliminated by sharing the machine
  definition.
- Image availability is still an external risk, but now it's the risk local
  developers already accepted (and can pin: `postgres:16` is pinned;
  `pgsty/minio:latest` is the author's original choice and could be pinned
  to a release tag).
- Cost: slightly slower than native `services:` (container start via the
  Docker socket) and one job's minutes per run.
