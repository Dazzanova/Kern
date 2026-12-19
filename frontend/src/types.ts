// Types mirroring the FastAPI response schemas in src/kern (schemas.py and
// the report builders). Optional fields are rendered defensively: a report
// can legitimately lack data ("insufficient_data" windows, no reference
// sample, and so on).

export type Stage = "candidate" | "production" | "archived" | string;

export interface ModelVersion {
  id: number;
  name: string;
  version: string;
  stage: Stage;
  metrics: Record<string, number | null>;
  created_at: string;
  promoted_at: string | null;
}

export interface ModelList {
  versions: ModelVersion[];
}

export interface ReadyState {
  ready: boolean;
  model_version: string;
  database: boolean;
  object_store: boolean;
}

export interface PredictionRequest {
  timestamp: string;
  temperature_c: number;
  humidity_pct: number;
}

export interface PredictionResponse {
  request_id: string;
  model_version: string;
  prediction_mw: number;
  inference_latency_ms: number;
}

export interface BatchPredictionResponse {
  request_id: string;
  model_version: string;
  batch_size: number;
  total_processing_time_ms: number;
  predictions: number[];
}

export interface TelemetrySummary {
  requests: number;
  records: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  mean_ms: number;
  dropped_events: number;
  failed_events: number;
  last_flush_at: string | null;
  window: string;
}

export interface PerformanceReport {
  window: string;
  model_version: string;
  mae: number | null;
  rmse: number | null;
  samples: number;
  coverage?: number | null;
}

export interface DriftCheck {
  feature: string;
  method: string;
  statistic: number | null;
  p_value: number | null;
  sample_size: number;
  status: "pass" | "warn" | "fail" | "insufficient_data" | string;
}

export interface DriftReport {
  window: string;
  model_version: string;
  sample_size: number;
  status: string;
  checks: DriftCheck[];
}

export interface Incident {
  id: number;
  dedupe_key: string;
  model_name: string;
  model_version: string;
  kind: string;
  subject: string;
  severity: "critical" | "warning" | string;
  status: "open" | "resolved" | string;
  summary: string;
  details: Record<string, unknown>;
  first_seen: string;
  last_seen: string;
  resolved_at: string | null;
}

export interface ShadowState {
  model_name: string;
  shadow_version: string | null;
}

export interface ShadowReport {
  window: string;
  shadow_version: string | null;
  production_version: string | null;
  paired_samples: number;
  shadow_mae?: number | null;
  production_mae?: number | null;
  verdict: "inconclusive" | "shadow_better" | "shadow_worse" | "tie" | string;
}

export interface CanaryState {
  model_name: string;
  canary_version: string | null;
  fraction: number | null;
  attached_at: string | null;
}

export interface CanaryReport {
  window: string;
  canary_version: string | null;
  production_version: string | null;
  fraction: number | null;
  served: { production: number; canary: number };
  observed_fraction?: number | null;
  production?: { samples: number; mae: number | null } | null;
  canary?: { samples: number; mae: number | null } | null;
  verdict: "inconclusive" | "canary_better" | "canary_worse" | "tie" | string;
}

export interface RollbackEvent {
  id: number;
  model_name: string;
  decision: string;
  from_version: string;
  to_version: string;
  trigger: string;
  reasons: string[];
  created_at?: string;
}

export interface ActionOutcome {
  ok: boolean;
  status: number;
  message: string;
  reasons?: string[];
  body?: unknown;
}
