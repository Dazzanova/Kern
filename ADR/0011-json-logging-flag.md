# ADR 0011: JSON logging behind a flag, installed idempotently

- Status: Accepted
- Scope: `kern/logging_config.py`

## Context

Logs have two audiences with opposite needs: a log pipeline (Loki, Elastic,
Datadog) wants one machine-parseable object per line, while a developer at a
terminal wants readable text — and a JSON log line in a terminal is actively
hostile to read. Also, the application's `lifespan` runs on every start —
tests restart it dozens of times per run and `uvicorn --reload` restarts it
on every save.

## Decision

JSON logging is opt-in via `KERN_LOG_JSON=true`; the default leaves logging
untouched so local output stays readable. The installer is idempotent: it
adds a single `StreamHandler` with the JSON formatter to the root logger
only if one is not already present, so repeated startups cannot stack
handlers and duplicate every line.

## Consequences

- Zero behavior change for existing users; production opts in with one env
  var.
- The duplicate-handler bug — a classic embarrassing production find — is
  designed out, and a unit test pins the idempotency.
- Cost: two code paths for log formatting exist, and structured *fields*
  beyond the standard ones (request_id, model_version) are only attached
  where call sites bother to set them.
