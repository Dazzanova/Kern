# ADR 0007: A failing canary falls back to production

- Status: Accepted
- Scope: `kern/serving/runtime.py` (`predict_with_canary`)

## Context

A canary is serving real users by definition. If the candidate model raises
— a shape bug, an OOM, a corrupt artifact — the request can fail with the
canary or succeed with production.

## Decision

`predict_with_canary` catches any exception from the candidate's `predict`,
logs it, and answers with the production model instead, marking the event
`canary_fallback=true` so the telemetry records how often fallback happened.
The canary assignment is *not* detached automatically: the report
(`/canary/report`) and the human decide that; fallback is a safety net, not
a policy.

## Consequences

- Availability is never traded for accuracy during a rollout: the worst case
  is production-grade answers, plus an error rate visible in the canary
  report.
- The fallback rate is a first-class signal: a "healthy" canary that keeps
  falling back is failing in the most embarrassing way — silently — and the
  flag makes it loud.
- Cost: a pathological canary adds one exception's latency to the requests it
  poisons. An auto-detach threshold on the fallback rate is future work.
