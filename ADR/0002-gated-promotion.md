# ADR 0002: Promotion requires a measured win and a clean slate

- Status: Accepted
- Scope: `kern/policy.py`, serving promotion route

## Context

Automated retraining makes promoting a new model easy — too easy. A
candidate that is merely *different*, or one that lands while the current
production version is actively burning, makes every future problem harder to
attribute.

## Decision

Promotion is blocked unless, on comparable temporal holdouts, the candidate's
holdout MAE improves on production's by at least `promotion_min_improvement`
(2% by default) **and** no critical incident is open for the model. Every
decision — allowed, blocked, or forced — is recorded in `promotion_decisions`
with its reasons and metrics. `force` exists as an escape hatch for humans,
but it is labelled `forced` in the audit trail, never `allowed`.

## Consequences

- Every production version earned its slot; the audit trail answers "why is
  v4 live?" without archaeology.
- The gate is relative (see ADR 0008), so it survives dataset changes.
- The holdout window is the candidate's, compared against production metrics
  computed on its own holdout — a subtle fairness point: a candidate that
  looks better merely because it was evaluated on an easier week is caught
  by requiring comparable windows.
- Cost: genuinely better-but-marginal models wait for the next gate pass, and
  a human can still force them.
