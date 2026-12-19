# ADR 0013: Real open grid and weather data; tests stay synthetic

- Status: Accepted
- Scope: `scripts/build_dataset.py`, `data/`, `kern/config.py`

## Context

The original dataset was a 2,000-row synthetic generator: fast to produce
and perfectly deterministic, but every number derived from it — MAE,
benchmark throughput records, incident thresholds — was meaningless for a
platform whose pitch is reliability on real load. At the same time, the test
suite needs exactly the opposite properties: hermetic, fast, and
deterministic, with no network.

## Decision

- **Shipped data is real**: German national electricity load (ENTSO-E
  Transparency, redistributed by Open Power System Data, CC BY 4.0) joined
  with Berlin weather — temperature and relative humidity — from ERA5 via the
  Open-Meteo archive API (CC BY 4.0). `scripts/build_dataset.py` rebuilds
  the CSVs from those sources with no credentials, checks hourly
  completeness, and refuses to write a dataset with gaps above 1%.
  Train = 2017-01-01 → 2018-12-31 (two full annual cycles); holdout =
  2019-Q1.
- **Tests stay synthetic**: `generate_dataset` keeps producing the small
  deterministic fixtures the suite trains its test baseline on.
- GEFCom2014 was considered and rejected: no humidity field (the feature
  schema requires it), and distribution rights are murky for a competition
  dataset versus the CC BY 4.0 sources above.
- Absolute incident thresholds were retuned for the real data's scale
  (ADR 0008); the relative promotion gate needed no change.

## Consequences

- README metrics, benchmark artifacts, and default thresholds describe a real
  60 GW grid, and every number is reproducible by re-running one script.
- Attribution obligations from both CC BY 4.0 sources are recorded in the
  README's data section.
- Cost: `data/` is now ~1 MB of real CSVs, the weather join (Berlin vs.
  national load) is a documented simplification, and the test baseline
  remains a different distribution from production data — deliberate, since
  tests assert behavior, not forecast skill.
