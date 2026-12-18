const $ = (selector) => document.querySelector(selector);
const API = "";
let refreshTimer;

function number(value, digits = 1) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
}

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[char]);
}

async function get(path) {
  const response = await fetch(`${API}${path}`, { headers: { Accept: "application/json" } });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.add("show");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.remove("show"), 2800);
}

function setState(element, status, fallback = "Unknown") {
  const text = status || fallback;
  element.textContent = text.replaceAll("_", " ");
  element.className = `check-state ${["ok", "healthy", "pass", "no incidents"].includes(String(status).toLowerCase()) ? "good" : ["fail", "critical"].includes(String(status).toLowerCase()) ? "bad" : ["warn", "degraded"].includes(String(status).toLowerCase()) ? "warn" : ""}`;
}

async function loadStatus() {
  const [health, ready] = await Promise.allSettled([get("/health"), get("/ready")]);
  if (health.status === "fulfilled") {
    $("#service-status").textContent = health.value.status === "ok" ? "Operational" : "Degraded";
    $("#service-detail").textContent = ready.status === "fulfilled" && ready.value.ready ? "Database and object store ready" : "API responding; checking dependencies";
  } else {
    $("#service-status").textContent = "Offline";
    $("#service-detail").textContent = "Could not reach the Kern API";
    $(".live-indicator").innerHTML = "<i class='offline-dot'></i> API unavailable";
  }
}

async function loadModels() {
  const data = await get("/models");
  const versions = data.versions || [];
  const production = versions.find((item) => item.stage === "production") || versions[0];
  $("#model-version").textContent = production ? production.version : "None";
  $("#model-name").textContent = production ? production.name : "Register a model to begin";
  $("#registry-model-name").textContent = production ? production.name : "No registered model";
  $("#registry-model-version").textContent = production ? `Version ${production.version}` : "—";
  $("#registry-stage").textContent = production ? production.stage : "—";
  $("#model-mae").textContent = production?.metrics?.mae != null ? `${number(production.metrics.mae)} MW` : "—";
  $("#model-rmse").textContent = production?.metrics?.rmse != null ? `${number(production.metrics.rmse)} MW` : "—";
  $("#registry-list").innerHTML = versions.length ? versions.map((item) => `
    <div class="registry-row"><span>${escapeHtml(item.version)} <small>· ${escapeHtml(item.stage)}</small></span><small>${escapeHtml(item.created_at ? new Date(item.created_at).toLocaleDateString() : "")}</small></div>
  `).join("") : '<div class="empty-state">No model versions registered.</div>';
}

async function loadTelemetry() {
  const data = await get("/telemetry/summary?window=1h");
  $("#request-count").textContent = number(data.requests, 0);
  $("#mean-latency").textContent = number(data.mean_ms);
  const parts = [`${number(data.records, 0)} prediction records`];
  if (data.dropped_events) parts.push(`${number(data.dropped_events, 0)} dropped`);
  if (data.failed_events) parts.push(`${number(data.failed_events, 0)} write failures`);
  $("#request-detail").textContent = parts.join(" · ");
  $("#latency-detail").textContent = `p95 ${number(data.p95_ms)} ms · p50 ${number(data.p50_ms)} ms`;
}

function renderChecks(container, checks, labelKey = "feature") {
  if (!checks?.length) {
    container.innerHTML = '<div class="empty-state">No checks available yet.</div>';
    return;
  }
  container.innerHTML = checks.slice(0, 8).map((check) => `
    <div class="check-row"><span>${escapeHtml(check[labelKey] || check.feature || "Check")} · ${escapeHtml(check.check_type || check.method || "status")}</span><strong>${escapeHtml(check.status || "unknown")}${check.statistic != null ? ` (${number(check.statistic, 3)})` : ""}</strong></div>
  `).join("");
}

async function loadMonitoring() {
  const window = $("#window-select").value;
  const [qualityResult, driftResult] = await Promise.allSettled([
    get(`/quality/report?window=${window}`),
    get(`/drift/report?window=${window}`),
  ]);
  if (qualityResult.status === "fulfilled") {
    const data = qualityResult.value;
    const statuses = (data.checks || []).map((check) => check.status);
    setState($("#quality-state"), statuses.includes("fail") ? "fail" : statuses.includes("warn") ? "warn" : statuses.length ? "pass" : data.sample_count ? "pass" : "no data");
    renderChecks($("#quality-checks"), data.checks || []);
  } else {
    setState($("#quality-state"), "unavailable");
    $("#quality-checks").innerHTML = '<div class="empty-state">Quality report could not be loaded.</div>';
  }
  if (driftResult.status === "fulfilled") {
    const data = driftResult.value;
    const statuses = (data.checks || []).map((check) => check.status);
    const overall = data.status || (statuses.includes("fail") ? "fail" : statuses.includes("warn") ? "warn" : statuses.length ? "pass" : "no data");
    setState($("#drift-state"), overall);
    renderChecks($("#drift-checks"), data.checks || []);
    if (!data.checks?.length && data.status === "insufficient_data") {
      $("#drift-checks").innerHTML = `<div class="empty-state">Collecting samples (${number(data.sample_size, 0)} so far); drift checks need more data.</div>`;
    }
  } else {
    setState($("#drift-state"), "unavailable");
    $("#drift-checks").innerHTML = '<div class="empty-state">Drift report could not be loaded.</div>';
  }
}

async function loadIncidents() {
  const data = await get("/incidents?status=open&limit=20");
  const incidents = data.incidents || [];
  $("#incident-count").textContent = incidents.length;
  if (!incidents.length) {
    $("#incident-list").innerHTML = '<div class="empty-state">No open incidents. Your model is looking good.</div>';
    return;
  }
  $("#incident-list").innerHTML = incidents.map((incident) => `
    <div class="incident-item"><div class="incident-title"><i class="severity-dot ${escapeHtml(incident.severity)}"></i>${escapeHtml(incident.kind)} · ${escapeHtml(incident.subject)}</div><p>${escapeHtml(incident.summary)}</p><time>${incident.first_seen ? new Date(incident.first_seen).toLocaleString() : ""}</time></div>
  `).join("");
}

async function loadDashboard() {
  const jobs = [loadStatus(), loadModels(), loadTelemetry(), loadMonitoring(), loadIncidents()];
  const results = await Promise.allSettled(jobs);
  const failures = results.filter((result) => result.status === "rejected");
  $("#updated-at").textContent = `Updated ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
  if (failures.length === jobs.length) showToast("Could not load dashboard data. Is the API running?");
}

$("#prediction-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const result = $("#prediction-result");
  const button = $("#predict-button");
  button.disabled = true;
  button.innerHTML = "Generating…";
  result.className = "prediction-result hidden";
  try {
    const timestamp = new Date(form.get("timestamp"));
    if (Number.isNaN(timestamp.getTime())) throw new Error("Choose a valid target time.");
    const data = await fetch(`${API}/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify({
        timestamp: timestamp.toISOString(),
        temperature_c: Number(form.get("temperature_c")),
        humidity_pct: Number(form.get("humidity_pct")),
      }),
    });
    const body = await data.json();
    if (!data.ok) throw new Error(body.detail ? JSON.stringify(body.detail) : `${data.status} ${data.statusText}`);
    result.className = "prediction-result";
    result.innerHTML = `<strong>${number(body.prediction_mw, 2)} MW</strong><small>Model ${escapeHtml(body.model_version)} · ${number(body.inference_latency_ms)} ms · Request ${escapeHtml(body.request_id.slice(0, 8))}</small>`;
    await Promise.allSettled([loadTelemetry(), loadMonitoring()]);
  } catch (error) {
    result.className = "prediction-result error";
    result.innerHTML = `<strong>Forecast failed</strong><small>${escapeHtml(error.message)}</small>`;
  } finally {
    button.disabled = false;
    button.innerHTML = 'Generate forecast <span>→</span>';
  }
});

$("#outcome-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = new FormData(event.currentTarget);
  const result = $("#outcome-result");
  const button = $("#outcome-button");
  const target = new Date(form.get("target_ts"));
  const actual = Number(form.get("actual_mw"));
  if (Number.isNaN(target.getTime()) || !Number.isFinite(actual) || actual < 0) {
    result.className = "prediction-result error";
    result.textContent = "Enter a valid target time and a non-negative actual load.";
    return;
  }
  button.disabled = true;
  button.innerHTML = "Submitting…";
  result.className = "prediction-result hidden";
  try {
    const token = String(form.get("api_token") || "").trim();
    const headers = { "Content-Type": "application/json", Accept: "application/json" };
    if (token) headers.Authorization = `Bearer ${token}`;
    const response = await fetch(`${API}/outcomes`, {
      method: "POST",
      headers,
      body: JSON.stringify({ observations: [{ target_ts: target.toISOString(), actual_mw: actual }] }),
    });
    const body = await response.json();
    if (!response.ok) {
      const detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body);
      if (response.status === 401) throw new Error("Unauthorized. Check the API token and try again.");
      throw new Error(detail);
    }
    result.className = "prediction-result";
    result.innerHTML = `<strong>Outcome recorded</strong><small>${number(body.inserted, 0)} new · ${number(body.updated, 0)} updated · Target ${escapeHtml(target.toLocaleString())}</small>`;
    event.currentTarget.elements.api_token.value = "";
    await Promise.allSettled([loadDashboard()]);
  } catch (error) {
    result.className = "prediction-result error";
    result.innerHTML = `<strong>Could not record outcome</strong><small>${escapeHtml(error.message)}</small>`;
  } finally {
    button.disabled = false;
    button.innerHTML = 'Submit actual outcome <span>→</span>';
  }
});

$("#refresh-button").addEventListener("click", loadDashboard);
$("#window-select").addEventListener("change", loadMonitoring);
const timestampField = $("input[name='timestamp']");
const localNow = new Date(Date.now() - new Date().getTimezoneOffset() * 60000);
timestampField.value = localNow.toISOString().slice(0, 16);
$("input[name='target_ts']").value = localNow.toISOString().slice(0, 16);
loadDashboard();
refreshTimer = setInterval(loadDashboard, 30000);
window.addEventListener("beforeunload", () => clearInterval(refreshTimer));
