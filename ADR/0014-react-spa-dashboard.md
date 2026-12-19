# ADR 0014: React SPA dashboard, built with Vite and served by the API

- Status: Accepted
- Scope: `frontend/`, `kern/serving/routes/dashboard.py`

## Context

The original dashboard was a 317-line vanilla-JS page: serviceable, but with
no charts and — critically — no UI for the platform's distinguishing
features (gated promotion, shadow, canary, rollback). A resume-facing
platform also wanted a frontend with a real toolchain: TypeScript types
against a typed API, a component architecture, and a production build.

## Decision

A **React SPA in `frontend/`**: Vite + React 19 + TypeScript (strict) +
Tailwind + Recharts, four views (Overview, Rollout console, Monitoring,
Incidents), a typed API client mirroring the pydantic schemas, and the
operator token kept in `localStorage` and attached only to mutations.
`vite build` emits static files to `frontend/dist`, which FastAPI serves:
`/` and a catch-all fallback return the shell, `/assets/*` serves hashed
bundles with a path-traversal guard, and the router that owns the catch-all
is **registered last** so every real API route matches first. Rejected:
Next.js — its value is SSR/streaming, which would mean a second Node
service, a CORS surface, and split deployments, none of which a
behind-one-origin dashboard needs. Rejected: keeping vanilla JS — no type
safety against the API and no component reuse across views.

## Consequences

- One origin, no CORS, one deployment artifact; the API stays the only
  runtime process. The Docker image builds the bundle in a Node stage and
  copies it in — no Node at runtime.
- Unknown GET paths return the SPA shell (standard client-side routing
  behavior); unknown *methods* still 4xx. The metrics label for the
  catch-all is the route template (ADR 0009 still holds).
- SPA tests run only when a build exists (they skip otherwise); the CI
  integration job builds the bundle first so the tests execute there.
- Cost: a Node toolchain in a Python project — contained in `frontend/`,
  verified by its own CI job, and justified by what the console showcases.
