"""Keep the public demo alive: one forecast, one outcome, one evaluation cycle.

Run on a schedule (GitHub Actions cron, see .github/workflows/demo-seed.yml)
against a deployed instance so the dashboard shows live traffic:

    KERN_API_TOKEN=... DEMO_URL=https://kern-demo.fly.dev \
        uv run python scripts/seed_demo.py

The forecast targets one hour in the past, so the recorded outcome pairs
with it immediately and the scheduled evaluation can consume the pair on
its next cycle. Outcomes are the prediction plus a small seeded deviation,
which keeps the accuracy report honest about *this being demo data*.
"""

import math
import os
import random
import sys
from datetime import UTC, datetime, timedelta

import httpx

TOKEN = os.environ.get("KERN_API_TOKEN", "")
URL = os.environ.get("DEMO_URL", "").rstrip("/")
if not URL:
    raise SystemExit("DEMO_URL is required (e.g. https://kern-demo.fly.dev)")


def plausible_weather(at: datetime) -> tuple[float, float]:
    """Seasonal Berlin-ish weather for the given hour, no external calls."""
    day_of_year = at.timetuple().tm_yday
    season = math.sin(2 * math.pi * (day_of_year - 100) / 365)
    hour = at.hour
    daily = math.sin(2 * math.pi * (hour - 14) / 24)
    temperature = 12 + 9 * season + 4 * daily + random.uniform(-1.5, 1.5)
    humidity = 72 - 0.6 * daily + random.uniform(-8, 8)
    return round(temperature, 1), round(max(20, min(100, humidity)), 1)


def main() -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN else {}
    client = httpx.Client(base_url=URL, headers=headers, timeout=30)

    health = client.get("/health")
    health.raise_for_status()

    target = (datetime.now(UTC) - timedelta(hours=1)).replace(
        minute=0, second=0, microsecond=0
    )
    temperature, humidity = plausible_weather(target)

    prediction = client.post(
        "/predict",
        json={
            "timestamp": target.isoformat(),
            "temperature_c": temperature,
            "humidity_pct": humidity,
        },
    )
    prediction.raise_for_status()
    predicted_mw = prediction.json()["prediction_mw"]

    actual_mw = predicted_mw * (1 + random.uniform(-0.012, 0.012))
    observation = {"target_ts": target.isoformat(), "actual_mw": round(actual_mw, 2)}
    outcome = client.post("/outcomes", json={"observations": [observation]})
    outcome.raise_for_status()

    evaluation = client.post("/evaluate")
    evaluation.raise_for_status()

    print(
        f"seeded {target.isoformat()}: forecast {predicted_mw:.0f} MW, "
        f"outcome {actual_mw:.0f} MW, cycle {evaluation.status_code}"
    )


if __name__ == "__main__":
    sys.exit(main())
