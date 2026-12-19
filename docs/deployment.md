# Deploying the Kern demo (Fly.io + Neon + Cloudflare R2, $0 within free tiers)

The serving platform runs as one Fly.io machine from the same Docker image CI
builds; PostgreSQL is managed Neon; object storage is Cloudflare R2 (S3
compatible — the registry already speaks boto3 + endpoint URLs). No MinIO and
no compose in the cloud: real managed stores, real TLS.

Estimated time: 30–45 minutes. Everything below stays within the free tiers
of all three services (Fly asks for a card on file but does not charge for a
single shared-256MB machine with this traffic profile).

## 1. Accounts

- [fly.io](https://fly.io) — install the CLI: `curl -L https://fly.io/install.sh | sh`
- [neon.tech](https://neon.tech) — create a project, copy the connection string
  (it looks like `postgresql://user:pass@ep-....neon.tech/neondb?sslmode=require`)
- [Cloudflare R2](https://developers.cloudflare.com/r2/) — create a bucket
  (e.g. `kern-models`) and an API token with Object Read & Write on it; copy
  the S3 endpoint (`https://<account_id>.r2.cloudflarestorage.com`)

## 2. Launch the app

```bash
fly launch --no-deploy        # detects fly.toml; choose your app name,
                              # then edit the `app =` line in fly.toml to match
```

## 3. Secrets

Generate an operator token and set everything the platform needs:

```bash
fly secrets set \
  KERN_DATABASE_URL="postgresql://...neon.tech/neondb?sslmode=require" \
  KERN_S3_ENDPOINT="https://<account_id>.r2.cloudflarestorage.com" \
  KERN_S3_BUCKET="kern-models" \
  KERN_S3_ACCESS_KEY="<r2 access key id>" \
  KERN_S3_SECRET_KEY="<r2 secret access key>" \
  KERN_API_TOKEN="$(openssl rand -hex 32)" \
  KERN_RATE_LIMIT_RPS="5" \
  KERN_RATE_LIMIT_BURST="16" \
  KERN_LOG_JSON="true"
```

Notes:
- `KERN_RATE_LIMIT_RPS` is deliberately conservative: this is an
  advisory in-process limiter (ADR 0010), and on a 256MB shared machine the
  model inference is the scarce resource.
- The dashboard stays readable without the token; every mutating endpoint
  (promote, shadow, canary, outcomes, evaluate, rollback) requires it.

## 4. First deploy + baseline registration

```bash
fly deploy
# one-off: train the baseline on the machine and register it
fly ssh console -C "cd /app && uv run --no-sync python -m kern.training.train \
  && uv run --no-sync python scripts/register_baseline.py"
```

(`fly ssh console` needs `fly ssh establish` first on some setups.) The
init step is idempotent — identical artifacts re-register as a no-op
(ADR 0001), so re-running it is safe.

Verify: `curl https://<app>.fly.dev/ready` → `{"ready": true, ...}`.

## 5. Keep the demo alive (seeder)

The demo looks dead without traffic. The **Demo seed** workflow sends one
forecast, one outcome, and one evaluation cycle every 30 minutes. Add two
repository secrets (Settings → Secrets and variables → Actions):

- `DEMO_URL` — `https://<app>.fly.dev`
- `DEMO_TOKEN` — the `KERN_API_TOKEN` value from step 3

Then run it once from the Actions tab to confirm it works. Secrets on a
public repository are never exposed to PRs or logs.

## 6. README

Add the demo URL under the badges:

```markdown
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen.svg)](https://<app>.fly.dev)
```

## Operating notes

- **Neon autosuspends** between activity. The 30-minute seeder doubles as a
  keep-warm pulse, so this should not bite; expect a slower first request if
  you disable the seeder.
- **Rollbacks**: `fly releases rollback` for platform-level incidents; model
  rollbacks are the API's own `/rollback` (that is the point of the project).
- **Logs**: `fly logs` shows the structured JSON stream (`KERN_LOG_JSON=true`).
- **Metrics**: `https://<app>.fly.dev/metrics` is scrape-ready if you ever
  point a Prometheus at it.
- **Costs**: one always-on shared-256MB machine stays inside Fly's free
  allowance; Neon free tier is generous at this traffic; R2 free tier covers
  10 GB — model artifacts are kilobytes. If Fly's policy changes, set
  `auto_stop_machines = true` in fly.toml and accept cold starts.
