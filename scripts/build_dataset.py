"""Build data/train.csv and data/test.csv from open data sources.

Sources (both CC BY 4.0, no credentials required):

- German national electricity load: ENTSO-E Transparency, redistributed by
  Open Power System Data (https://open-power-system-data.org), column
  ``DE_load_actual_entsoe_transparency``.
- Berlin weather (temperature, relative humidity): ERA5 via the Open-Meteo
  archive API (https://open-meteo.com/en/docs/historical-weather-api).

Split: train = 2017-01-01 through 2018-12-31 (two full annual cycles),
holdout = 2019-Q1. All timestamps are UTC, matching the serving convention
(naive input is read as UTC).

Usage:

    uv run python scripts/build_dataset.py [--opsd-cache PATH]

The Open Power System Data file is ~130 MB; ``--opsd-cache`` points at a
previously downloaded copy to avoid re-fetching. The script refuses to write
a dataset whose merged coverage is below 99% of the expected hourly rows.
"""

import argparse
import sys
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402
import pandas as pd  # noqa: E402

OPSD_URL = (
    "https://data.open-power-system-data.org/time_series/2020-10-06/"
    "time_series_60min_singleindex.csv"
)
OPSD_LOAD_COLUMN = "DE_load_actual_entsoe_transparency"

LATITUDE = 52.52  # Berlin; a documented simplification of national weather.
LONGITUDE = 13.405

TRAIN_START, TRAIN_END = "2017-01-01", "2018-12-31"
TEST_START, TEST_END = "2019-01-01", "2019-03-31"

MIN_COVERAGE = 0.99
PLAUSIBLE_LOAD_MW = (10_000, 200_000)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--opsd-cache",
        default=None,
        help="path to a previously downloaded OPSD singleindex CSV",
    )
    return parser.parse_args(argv)


def load_actuals(cache: Path | None) -> pd.DataFrame:
    """Hourly German load with a naive-UTC timestamp index."""
    if cache is not None:
        print(f"reading cached OPSD file: {cache}")
        content = cache.read_bytes()
    else:
        print(f"downloading OPSD time series (~130 MB): {OPSD_URL}")
        with httpx.Client(timeout=300) as client:
            response = client.get(OPSD_URL)
            response.raise_for_status()
            content = response.content

    frame = pd.read_csv(
        BytesIO(content),
        usecols=["utc_timestamp", OPSD_LOAD_COLUMN],
    )
    frame["timestamp"] = pd.to_datetime(frame.pop("utc_timestamp"), utc=True)
    frame = frame.rename(columns={OPSD_LOAD_COLUMN: "load_mw"})
    return frame.dropna(subset=["load_mw"])


def load_weather(start: str, end: str) -> pd.DataFrame:
    """Hourly Berlin temperature and humidity for the window, from ERA5."""
    chunks = []
    with httpx.Client(timeout=120) as client:
        for year in range(int(start[:4]), int(end[:4]) + 1):
            chunk_start = max(start, f"{year}-01-01")
            chunk_end = min(end, f"{year}-12-31")
            if chunk_start > chunk_end:
                continue
            print(f"fetching Open-Meteo archive {chunk_start} .. {chunk_end}")
            response = client.get(
                "https://archive-api.open-meteo.com/v1/archive",
                params={
                    "latitude": LATITUDE,
                    "longitude": LONGITUDE,
                    "start_date": chunk_start,
                    "end_date": chunk_end,
                    "hourly": "temperature_2m,relative_humidity_2m",
                    "timezone": "UTC",
                },
            )
            response.raise_for_status()
            payload = response.json()["hourly"]
            chunks.append(
                pd.DataFrame(
                    {
                        "timestamp": pd.to_datetime(payload["time"], utc=True),
                        "temperature_c": payload["temperature_2m"],
                        "humidity_pct": payload["relative_humidity_2m"],
                    }
                )
            )
    return pd.concat(chunks, ignore_index=True)


def main() -> None:
    args = parse_args()
    load = load_actuals(Path(args.opsd_cache) if args.opsd_cache else None)
    weather = load_weather(TRAIN_START, TEST_END)

    merged = load.merge(weather, on="timestamp", how="inner")
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    def window(start: str, end: str) -> pd.DataFrame:
        """Slice one inclusive date window and validate hourly coverage."""
        begin = pd.Timestamp(start, tz="UTC")
        finish = pd.Timestamp(end, tz="UTC") + pd.Timedelta(hours=23)
        expected = int((finish - begin) // pd.Timedelta(hours=1)) + 1
        rows = merged[
            merged["timestamp"].between(begin, finish)
        ].dropna(subset=["temperature_c", "humidity_pct", "load_mw"])
        coverage = len(rows) / expected
        print(f"window {start}..{end}: {len(rows)}/{expected} rows ({coverage:.4%})")
        if coverage < MIN_COVERAGE:
            raise SystemExit(f"coverage {coverage:.4%} below {MIN_COVERAGE:.0%}; aborting")
        return rows

    train_rows = window(TRAIN_START, TRAIN_END)
    test_rows = window(TEST_START, TEST_END)

    for name, rows in (("train", train_rows), ("test", test_rows)):
        if not rows["load_mw"].between(*PLAUSIBLE_LOAD_MW).all():
            raise SystemExit(f"implausible load values in {name}")
        if not rows["humidity_pct"].between(0, 100).all():
            raise SystemExit(f"implausible humidity values in {name}")

    def to_csv(rows: pd.DataFrame, path: Path) -> None:
        timestamps = rows["timestamp"].dt.tz_localize(None)
        frame = pd.DataFrame(
            {
                "timestamp": timestamps.dt.strftime("%Y-%m-%d %H:%M:%S"),
                "temperature_c": rows["temperature_c"].astype(float),
                "humidity_pct": rows["humidity_pct"].astype(float),
                "hour": timestamps.dt.hour.astype(int),
                "day_of_week": timestamps.dt.dayofweek.astype(int),
                "is_weekend": (timestamps.dt.dayofweek >= 5).astype(int),
                "load_mw": rows["load_mw"].astype(float),
            }
        )
        frame.to_csv(path, index=False)
        print(f"wrote {path} ({len(frame)} rows)")

    to_csv(train_rows, ROOT / "data" / "train.csv")
    to_csv(test_rows, ROOT / "data" / "test.csv")

    print(f"load range: {merged['load_mw'].min():.0f} .. {merged['load_mw'].max():.0f} MW")
    print("next: uv run python -m kern.training.train")


if __name__ == "__main__":
    main()
