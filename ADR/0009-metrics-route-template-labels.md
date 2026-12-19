# ADR 0009: Prometheus labels use route templates, not raw paths

- Status: Accepted
- Scope: `kern/serving/metrics.py`

## Context

The serving middleware counts and times every HTTP request. The obvious
label — the request path — is unbounded: `/models/{name}/{version}/promote`
has as many label values as there have ever been model versions, and any
unmatched URL (scanners, typos) mints a new one. Prometheus stores each
unique label set as its own time series; unbounded labels are a well-known
way to take a monitoring stack down.

## Decision

Metrics label by the *matched route template*
(`/models/{name}/{version}`), read from `request.scope["route"].path`;
requests that match no route land in a single `path="unmatched"` series.
The label set is therefore bounded by the 36 routes the app defines. The
served-model gauge tracks version as a label, but that series is bounded by
deliberate lifecycle: `set_served_version` removes the previous version's
series on every swap, so one gauge, one active series.

## Consequences

- Cardinality is structurally bounded; scraping cannot grow the series
  count.
- Per-version traffic is not visible in HTTP metrics — by design: that
  question is answered by the telemetry tables (per-event model version) and
  the version gauge.
- Cost: template labels cannot distinguish `/predict` callers from each
  other; per-client analytics was never a goal of this metric.
