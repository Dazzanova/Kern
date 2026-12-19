# ADR 0015: Public demo on Fly.io with managed Postgres and object storage

- Status: Accepted
- Scope: `fly.toml`, `docs/deployment.md`, `.github/workflows/demo-seed.yml`

## Context

A portfolio platform needs a clickable demo, and a public endpoint changes
the threat model: the development stack (compose with MinIO, empty API
token, no rate limit) is explicitly not safe to expose. Managed free tiers
also tell a better production story than a VPS running MinIO in a container.

## Decision

Deploy one Fly.io machine from the same Docker image CI builds, with
**Neon** as managed Postgres and **Cloudflare R2** as the S3-compatible
registry store (the platform already speaks boto3 with an endpoint URL —
MinIO was a local convenience, not a requirement). Hardening: a strong
`KERN_API_TOKEN` (dashboard stays read-only without it; all mutations
require the bearer), `KERN_RATE_LIMIT_RPS=5` (ADR 0010: protects the
256MB machine's inference), `KERN_LOG_JSON=true`, TLS terminated by Fly.
A scheduled GitHub Actions workflow seeds the demo every 30 minutes — one
forecast for the previous hour, one outcome (prediction ±1.2%, so the
accuracy report stays honest about demo data), one evaluation cycle —
which doubles as a keep-warm pulse for Neon's autosuspend.

## Consequences

- The demo answers instantly, shows live traffic, and costs $0 within all
  three free tiers.
- The evaluation cycle, incident detection, and rollback run against real
  traffic patterns in production-like conditions — the demo *is* the
  platform working, not a mock of it.
- Secrets live in Fly (app) and GitHub Actions (seeder); neither leaks into
  a public repo's code or logs.
- Costs: the seeder's outcomes are self-referential (prediction-derived), so
  accuracy numbers on the demo are demo-grade by construction — documented
  in the seeder docstring rather than hidden.
