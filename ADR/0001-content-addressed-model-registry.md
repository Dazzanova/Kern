# ADR 0001: Content-addressed, immutable model registry

- Status: Accepted
- Scope: `kern/registry.py`, `kern/storage/objects.py`

## Context

The platform promotes, rolls back, shadows, and canary-serves specific model
versions, and it verifies artifacts on every load. A registry keyed by
mutable names ("latest", "prod") could silently change meaning between the
moment a version is evaluated and the moment it is served.

## Decision

Every artifact is stored once under a key derived from its SHA-256 digest;
registering computes the digest, uploads via `put_if_absent`, and records
`artifact_sha256` in Postgres. Rows are never mutated: re-registering an
identical artifact is a no-op that returns the existing record, while the
same name+version with a different digest is an error. Loading a version
re-derives the digest and refuses to serve on mismatch — a promotion that
cannot be verified never happens, so the database cannot claim to serve
something this process could not run.

## Consequences

- Version identity is cryptographic, so audit rows (promotions, rollbacks,
  incidents) reference exactly the bytes they were decided about.
- `docker compose up` twice is safe: the deterministic baseline re-registers
  as a no-op, which is what makes a one-command demo stack possible.
- Cost: no artifact-level dedup beyond the digest (fine at this scale), and
  storage grows monotonically — pruning archived versions is future work.
