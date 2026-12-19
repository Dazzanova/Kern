import { useCallback, useEffect, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, getToken } from "../api";
import { Badge, formatMs, formatMw, Panel, Tile, ActionResult } from "../components/ui";
import type { Incident, ReadyState } from "../types";

/** Next 24 hourly records for the try-a-forecast curve, starting now. */
function nextDayRecords(temperatureC: number, humidityPct: number) {
  const records = [];
  const start = new Date();
  start.setMinutes(0, 0, 0);
  for (let hour = 1; hour <= 24; hour += 1) {
    const at = new Date(start.getTime() + hour * 3600_000);
    records.push({
      timestamp: at.toISOString().slice(0, 19),
      temperature_c: temperatureC,
      humidity_pct: humidityPct,
    });
  }
  return records;
}

export default function Overview() {
  const [ready, setReady] = useState<ReadyState | null>(null);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [temperature, setTemperature] = useState(18);
  const [humidity, setHumidity] = useState(60);
  const [curve, setCurve] = useState<{ hour: string; mw: number }[]>([]);
  const [latency, setLatency] = useState<number | null>(null);
  const [busy, setBusy] = useState(false);
  const [outcome, setOutcome] = useState<{ ok: boolean; status: number; message: string } | null>(null);

  const refresh = useCallback(() => {
    api.ready().then(setReady).catch(() => setReady(null));
    api
      .incidents("open", 5)
      .then((body) => setIncidents(body.incidents))
      .catch(() => setIncidents([]));
  }, []);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 15_000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const runForecast = async () => {
    setBusy(true);
    setOutcome(null);
    try {
      const response = await api.predictBatch(nextDayRecords(temperature, humidity));
      setLatency(response.total_processing_time_ms);
      const startHour = new Date().getHours() + 1;
      setCurve(
        response.predictions.map((mw, index) => ({
          hour: `${String((startHour + index) % 24).padStart(2, "0")}:00`,
          mw: Math.round(mw),
        })),
      );
    } catch (error) {
      setOutcome({
        ok: false,
        status: 0,
        message: error instanceof Error ? error.message : "forecast failed",
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-6">
      <div className="grid grid-cols-3 gap-4">
        <Tile
          label="Service"
          value={ready ? (ready.ready ? "ready" : "degraded") : "unknown"}
          sub={ready ? `db ${ready.database ? "up" : "down"} · object store ${ready.object_store ? "up" : "down"}` : undefined}
        />
        <Tile label="Serving model" value={ready?.model_version ?? "—"} sub="production version" />
        <Tile
          label="Open incidents"
          value={incidents.length}
          sub={incidents.length > 0 ? "needs investigation" : "no open incidents"}
        />
      </div>

      <Panel
        title="Try a forecast"
        hint={`One batched request for the next 24 hours${latency !== null ? ` · ${formatMs(latency)} round trip` : ""}`}
        actions={<span className="rounded-full bg-sky-500/15 px-2 py-0.5 text-xs text-sky-300">live inference</span>}
      >
        <div className="mb-4 flex flex-wrap items-end gap-4">
          <label className="text-xs text-slate-400">
            temperature (°C)
            <input
              type="number"
              min={-30}
              max={45}
              value={temperature}
              onChange={(event) => setTemperature(Number(event.target.value))}
              className="mt-1 block w-28 rounded-md border border-[var(--kern-border)] bg-[var(--kern-bg)] px-2 py-1.5 text-sm text-white outline-none focus:border-[var(--kern-accent)]"
            />
          </label>
          <label className="text-xs text-slate-400">
            humidity (%)
            <input
              type="number"
              min={0}
              max={100}
              value={humidity}
              onChange={(event) => setHumidity(Number(event.target.value))}
              className="mt-1 block w-28 rounded-md border border-[var(--kern-border)] bg-[var(--kern-bg)] px-2 py-1.5 text-sm text-white outline-none focus:border-[var(--kern-accent)]"
            />
          </label>
          <button
            onClick={runForecast}
            disabled={busy}
            className="rounded-md bg-[var(--kern-accent)]/15 px-4 py-2 text-sm font-medium text-[var(--kern-accent)] hover:bg-[var(--kern-accent)]/25 disabled:opacity-50"
          >
            {busy ? "forecasting…" : "Forecast next 24h"}
          </button>
        </div>
        <ActionResult outcome={outcome} />
        {curve.length > 0 && (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={curve} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <defs>
                  <linearGradient id="mw" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#34d399" stopOpacity={0.35} />
                    <stop offset="100%" stopColor="#34d399" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#1c2833" vertical={false} />
                <XAxis dataKey="hour" stroke="#64748b" fontSize={11} />
                <YAxis stroke="#64748b" fontSize={11} unit=" GW" domain={["auto", "auto"]} />
                <Tooltip
                  contentStyle={{ background: "#101820", border: "1px solid #1c2833", borderRadius: 8 }}
                  formatter={(value) => [formatMw(Number(value)), "forecast"]}
                />
                <Area type="monotone" dataKey="mw" stroke="#34d399" fill="url(#mw)" strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </Panel>

      <Panel title="Recent incidents" hint="Open issues from the scheduled detection cycle">
        {incidents.length === 0 ? (
          <p className="text-sm text-slate-400">No open incidents.</p>
        ) : (
          <ul className="flex flex-col divide-y divide-[var(--kern-border)]">
            {incidents.map((incident) => (
              <li key={incident.id} className="flex items-center justify-between gap-4 py-2">
                <div className="min-w-0">
                  <div className="truncate text-sm text-white">{incident.summary}</div>
                  <div className="text-xs text-slate-400">
                    {incident.kind} · {incident.model_version} · last seen{" "}
                    {new Date(incident.last_seen).toLocaleString()}
                  </div>
                </div>
                <Badge value={incident.severity} />
              </li>
            ))}
          </ul>
        )}
      </Panel>

      {!getToken() && (
        <p className="text-xs text-slate-500">
          Read-only view. Set an operator token (top right) to promote, roll out,
          or record outcomes.
        </p>
      )}
    </div>
  );
}
