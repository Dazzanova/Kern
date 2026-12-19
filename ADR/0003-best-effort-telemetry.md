# ADR 0003: Telemetry is best-effort with bounded queues

- Status: Accepted
- Scope: `kern/telemetry.py`, `kern/shadow.py` (recorders/writers)

## Context

Every prediction emits a telemetry event; every shadow prediction another.
The evaluation loop that feeds incidents and rollback *needs* that data, but
the request that produces it must not pay for it — a slow database write is
not an acceptable reason to fail a forecast.

## Decision

Recorders are bounded in-process queues (default 10,000 events); handlers
enqueue and return. A dedicated writer thread drains to Postgres. Overflow
drops events and increments a `dropped` counter; writer failures increment
`failed`. Both counters surface on `/telemetry/summary`, so data loss is
observable rather than silent.

## Consequences

- Prediction latency depends on the model and the queue, never on the
  database — this is also why the token-bucket rate limit (ADR 0010) is a
  fair proxy for inference capacity.
- Under sustained database outage the platform keeps serving; evaluation
  degrades to whatever survived, and the counters say exactly how much.
- Cost: events can be lost under load, and evaluation sees a sample, not the
  census. Acceptable — incident detection works on thousands of samples, and
  the alternative (unbounded queue) trades latency lies for memory lies.
