// Same-origin typed API client. The SPA is served by the FastAPI process
// itself, so no base URL and no CORS; during development Vite proxies the
// same paths. Mutations attach the operator token from localStorage.

import type {
  ActionOutcome,
  CanaryReport,
  CanaryState,
  DriftReport,
  Incident,
  ModelList,
  PerformanceReport,
  PredictionRequest,
  BatchPredictionResponse,
  PredictionResponse,
  ReadyState,
  ShadowReport,
  ShadowState,
  TelemetrySummary,
} from "./types";

const TOKEN_KEY = "kern_api_token";

export function getToken(): string {
  return window.localStorage.getItem(TOKEN_KEY) ?? "";
}

export function setToken(token: string): void {
  if (token) {
    window.localStorage.setItem(TOKEN_KEY, token);
  } else {
    window.localStorage.removeItem(TOKEN_KEY);
  }
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    throw new Error(`${path} failed: HTTP ${response.status}`);
  }
  return (await response.json()) as T;
}

interface ActionFailure {
  message: string;
  reasons?: string[];
}

/** Mutating helper: attaches the bearer token and normalizes 409/4xx bodies. */
async function act(
  path: string,
  method: string,
  body?: unknown,
): Promise<ActionOutcome> {
  const response = await fetch(path, {
    method,
    headers: {
      Accept: "application/json",
      ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
      ...(getToken() ? { Authorization: `Bearer ${getToken()}` } : {}),
    },
    ...(body !== undefined ? { body: JSON.stringify(body) } : {}),
  });

  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }

  const failure = payload as ActionFailure | null;
  const detail =
    (failure && typeof failure === "object" && "message" in failure && failure.message) ||
    (typeof payload === "object" &&
      payload !== null &&
      "detail" in (payload as Record<string, unknown>) &&
      String((payload as Record<string, unknown>).detail)) ||
    `HTTP ${response.status}`;

  const reasons =
    (failure && Array.isArray(failure.reasons) && failure.reasons.map(String)) ||
    (typeof payload === "object" &&
      payload !== null &&
      Array.isArray((payload as Record<string, unknown>).reasons) &&
      (payload as Record<string, unknown>).reasons) ||
    undefined;

  return {
    ok: response.ok,
    status: response.status,
    message: response.ok ? "ok" : detail,
    reasons: reasons as string[] | undefined,
    body: payload,
  };
}

export const api = {
  ready: () => get<ReadyState>("/ready"),
  models: () => get<ModelList>("/models"),
  telemetry: (window: string) =>
    get<TelemetrySummary>(`/telemetry/summary?window=${encodeURIComponent(window)}`),
  performance: (window: string) =>
    get<PerformanceReport>(`/performance/report?window=${encodeURIComponent(window)}`),
  drift: (window: string) =>
    get<DriftReport>(`/drift/report?window=${encodeURIComponent(window)}`),
  quality: (window: string) =>
    get<DriftReport>(`/quality/report?window=${encodeURIComponent(window)}`),
  incidents: (status: string, limit = 100) =>
    get<{ incidents: Incident[] }>(`/incidents?status=${status}&limit=${limit}`),
  shadow: () => get<ShadowState>("/shadow"),
  shadowReport: (window: string) =>
    get<ShadowReport>(`/shadow/report?window=${encodeURIComponent(window)}`),
  canary: () => get<CanaryState>("/canary"),
  canaryReport: (window: string) =>
    get<CanaryReport>(`/canary/report?window=${encodeURIComponent(window)}`),

  predictOne: (payload: PredictionRequest) =>
    fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }).then(async (response) => {
      if (!response.ok) throw new Error(`predict failed: HTTP ${response.status}`);
      return (await response.json()) as PredictionResponse;
    }),

  predictBatch: (records: PredictionRequest[]) =>
    fetch("/predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ records }),
    }).then(async (response) => {
      if (!response.ok) throw new Error(`predict/batch failed: HTTP ${response.status}`);
      return (await response.json()) as BatchPredictionResponse;
    }),

  recordOutcome: (targetTs: string, actualMw: number) =>
    act("/outcomes", "POST", { observations: [{ target_ts: targetTs, actual_mw: actualMw }] }),

  promote: (name: string, version: string, force = false) =>
    act(`/models/${name}/${version}/promote${force ? "?force=true" : ""}`, "POST"),

  attachShadow: (name: string, version: string) =>
    act(`/models/${name}/${version}/shadow`, "POST"),

  detachShadow: () => act("/shadow", "DELETE"),

  attachCanary: (name: string, version: string, fraction: number) =>
    act(`/models/${name}/${version}/canary?fraction=${fraction}`, "POST"),

  detachCanary: () => act("/canary", "DELETE"),

  rollback: () => act("/rollback", "POST"),

  evaluate: () => act("/evaluate", "POST"),
};
