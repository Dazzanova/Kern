# ADR 0005: Frozen model state swapped wholesale

- Status: Accepted
- Scope: `kern/serving/runtime.py` (`ModelState`), serving routes

## Context

A promotion or rollback changes which model serves traffic while requests are
in flight. The obvious designs — mutable fields on a shared state object, or
a lock around every read — either tear a request between two versions or put
a lock on the hottest path in the system.

## Decision

`ModelState` is a frozen dataclass: name, version, model, reference profile,
reference sample. Handlers capture it once at the top of the request; swaps
replace the object on `app.state.current` (promotion, rollback) with no
mutation. Because the object is frozen and replaced, a request that began
under v3 finishes under v3 even if v4 is promoted mid-flight.

## Consequences

- No locks, no atomics, no version-conditional branches on the read path —
  the prediction handler is exactly as fast after a promotion as before.
- The Prometheus served-version gauge (ADR 0009) is updated at the same
  three swap points, so it never disagrees with `app.state.current`.
- Cost: two model objects briefly coexist in memory during a swap (a few MB
  of XGBoost), and the very first request after a swap still pays normal
  inference cost — there is deliberately no warmup, because nothing got
  slower.
