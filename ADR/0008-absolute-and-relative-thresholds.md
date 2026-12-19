# ADR 0008: Relative promotion gate, absolute incident thresholds

- Status: Accepted
- Scope: `kern/config.py`, `kern/policy.py`, `kern/incidents.py`

## Context

Kern compares numbers in two places, and they are not the same problem.
Promotion asks "is the candidate better than production?" — a question about
*relative* error. Incident detection asks "is the service behaving badly?" —
a question about *absolute* error, and "badly" depends entirely on the grid
being forecast (90 MW is fine on a 60 GW system, catastrophic on a 900 MW
one).

## Decision

- The promotion gate is relative: a ≥2% holdout-MAE improvement (ADR 0002).
  It needs no retuning when the dataset, unit, or grid changes.
- Incident thresholds are absolute (`performance_mae_warn`,
  `performance_mae_fail`) and are expected to be tuned per deployment:
  defaults are set for the shipped German national-load dataset, and the
  README says so.

## Consequences

- The mechanism that decides *deployments* is portable; the mechanism that
  decides *pages* is not, and pretending otherwise would produce silent
  misses or constant noise.
- Dataset swaps (ADR 0013) do not touch the promotion gate but must revisit
  the incident thresholds — which is exactly the checklist the defaults
  encode.
- Cost: a fresh deployment has one manual tuning step. A calibrating
  baseline pass (thresholds from the holdout distribution) is future work.
