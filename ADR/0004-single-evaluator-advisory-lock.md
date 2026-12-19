# ADR 0004: One evaluator per database, guarded by a Postgres advisory lock

- Status: Accepted
- Scope: `kern/evaluation.py`

## Context

The detection cycle (quality → drift → performance → incidents → prune) is
started by every serving replica as a background thread. Two replicas
running the same cycle against the same database double-write incidents,
double-evaluate, and race on resolution.

## Decision

The whole cycle runs while holding one session-level Postgres advisory lock
(key `4815162342`, arbitrary but stable) on a dedicated connection for the
duration of the cycle. A second replica that finds the lock held simply
skips that cycle — evaluation is periodic, not queued work, so skipping is
correct.

## Consequences

- Exactly one evaluator is active per database, with no leader-election
  service, no lock table, and no new moving part: the database the platform
  already requires does the coordination.
- The lock is held for the whole cycle so replicas cannot interleave partial
  cycles (e.g. two replicas opening incidents for the same condition).
- Cost: a replica whose lock-holder crashed mid-cycle waits for the session
  lock to be released by connection teardown — a brief stall, not an outage,
  and far cheaper than running a coordination service for a two-digit
  replica count.
