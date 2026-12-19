from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="KERN_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql://kern:kern@localhost:5432/kern"
    test_database_url: str | None = None
    s3_endpoint: str = "http://localhost:9000"
    s3_bucket: str = "kern-models"
    s3_access_key: str = "kern"
    s3_secret_key: str = "kern-secret"
    telemetry_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    feature_sample_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    telemetry_queue_size: int = Field(default=10_000, gt=0)
    model_name: str = "load-forecast"
    # Empty disables auth on the promote and outcome-ingestion endpoints.
    api_token: str = ""
    # Advisory in-process rate limit for the prediction endpoints; 0 disables.
    rate_limit_rps: float = Field(default=0.0, ge=0.0)
    # Bucket capacity: the burst allowed before the rate limit applies.
    rate_limit_burst: int = Field(default=16, ge=1)
    # Emit structured JSON logs instead of plain text.
    log_json: bool = False
    # Where the built dashboard lives; empty uses frontend/dist at the repo root.
    static_dir: str = ""
    reference_sample_size: int = Field(default=1000, gt=0)
    drift_min_samples: int = Field(default=100, gt=0)
    # Seconds between scheduled detection cycles; 0 disables the loop.
    evaluation_interval: int = Field(default=300, ge=0)
    # Days of telemetry, checks, and resolved incidents to keep; 0 disables pruning.
    retention_days: int = Field(default=30, ge=0)
    performance_min_samples: int = Field(default=20, ge=1)
    # Absolute MW thresholds: tuned for the shipped German national-load
    # dataset (holdout MAE ~4,500 MW); retune per grid — see ADR 0008.
    performance_mae_warn: float = Field(default=5000.0, gt=0)
    performance_mae_fail: float = Field(default=6500.0, gt=0)
    # Relative holdout-MAE improvement a candidate needs to be promotable.
    promotion_min_improvement: float = Field(default=0.02, ge=0.0, lt=1.0)
    # Paired outcomes required before /shadow/report issues a verdict.
    shadow_min_samples: int = Field(default=20, ge=1)
    # Paired outcomes required on both sides before /canary/report issues a verdict.
    canary_min_samples: int = Field(default=20, ge=1)
    # Automated production rollback after a critical performance incident.
    rollback_enabled: bool = True
    # Only versions promoted within this many hours are auto-reverted; 0 disables.
    rollback_max_age_hours: float = Field(default=24.0, ge=0)
    # Minimum minutes between automatic rollback attempts for a model; 0 disables.
    rollback_cooldown_minutes: int = Field(default=60, ge=0)
    # Automated retraining after a critical performance incident.
    retrain_enabled: bool = True
    # Labeled rows required before training; fewer is a recorded skip.
    retrain_min_rows: int = Field(default=100, ge=2)
    # Days of labeled live traffic to collect.
    retrain_window_days: int = Field(default=30, ge=1)
    # Newest share of rows reserved as the temporal holdout.
    retrain_holdout_fraction: float = Field(default=0.2, gt=0.0, lt=1.0)
    # Minimum hours between automatic retraining decisions for a model; 0 disables.
    retrain_cooldown_hours: float = Field(default=24.0, ge=0)
    # Predictive capacity planning from serving telemetry.
    scaling_enabled: bool = True
    # How far ahead the plan forecasts.
    scaling_horizon_minutes: int = Field(default=60, ge=1)
    # Bucket size for history and forecast.
    scaling_step_minutes: int = Field(default=5, ge=1)
    # History used by the forecast.
    scaling_lookback_minutes: int = Field(default=60, ge=1)
    # Non-empty buckets required before recommending.
    scaling_min_buckets: int = Field(default=3, ge=1)
    # Sustainable request rate of one serving replica; hardware-dependent.
    scaling_rps_per_replica: float = Field(default=90.0, gt=0)
    # Share of replica capacity the plan may consume.
    scaling_target_utilization: float = Field(default=0.7, gt=0, le=1)
    # Floor and ceiling for every recommendation.
    scaling_min_replicas: int = Field(default=1, ge=1)
    scaling_max_replicas: int = Field(default=10, ge=1)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
