# ADR 0010: Advisory in-process rate limit on the prediction endpoints

- Status: Accepted
- Scope: `kern/serving/ratelimit.py`

## Context

`/predict` is the expensive, unauthenticated endpoint: one client with a
loop can starve inference for everyone. Two families of fix exist — a
dependency (`slowapi`, `fastapi-limiter`) or a hand-rolled limiter — and two
scopes — in-process or at the network edge.

## Decision

A hand-rolled, thread-safe token bucket (`rate_per_second`, `burst`) applied
as a FastAPI dependency on `/predict` and `/predict/batch`, off by default
(`KERN_RATE_LIMIT_RPS=0`). Excess requests receive `429` with a `Retry-After`
computed from the actual token deficit. No dependencies: `slowapi` drags in
a wider configuration world than needed, and `fastapi-limiter` requires
Redis — a whole extra service, a network hop on the hot path, and a new
failure mode, to count tokens in a single process.

The limiter is explicitly *advisory in-process protection*: it bounds one
replica's inference. It does not compose across replicas (N processes = N ×
rate) and stops nothing at the network layer. The README assigns the real
boundary to the edge (nginx/envoy/gateway), which is where load should die.

## Consequences

- ~40 auditable lines, a monotonic clock (NTP-immune), injectable time for
  deterministic tests, and per-configuration buckets so a settings change
  starts a clean bucket rather than mis-mixing token levels.
- Cost: no per-client fairness (one client can consume the whole bucket) —
  correct for protecting inference, wrong for protecting tenants; a shared
  store or edge limiter is the answer if tenants appear.
