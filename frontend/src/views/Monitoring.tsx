import { useCallback, useEffect, useState } from "react";
import {
  Bar,
  BarChart,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "../api";
import { Badge, formatMs, formatMw, Panel, Tile } from "../components/ui";
import type { DriftReport, PerformanceReport, TelemetrySummary } from "../types";

const WINDOWS = ["1h", "6h", "24h"] as const;

const STATUS_FILL: Record<string, string> = {
  pass: "#34d399",
  warn: "#f59e0b",
  fail: "#f43f5e",
  insufficient_data: "#475569",
};

/** Latency, accuracy, and drift for the serving window the operator picks. */
export default function Monitoring() {
  const [range, setRange] = useState<(typeof WINDOWS)[number]>("24h");
  const [telemetry, setTelemetry] = useState<TelemetrySummary | null>(null);
  const [performance, setPerformance] = useState<PerformanceReport | null>(null);
  const [drift, setDrift] = useState<DriftReport | null>(null);

  const refresh = useCallback(() => {
    api.telemetry(range).then(setTelemetry).catch(() => setTelemetry(null));
    api.performance(range).then(setPerformance).catch(() => setPerformance(null));
    api.drift(range).then(setDrift).catch(() => setDrift(null));
  }, [range]);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 30_000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  // One bar per feature-method pair from the drift report, sorted by feature.
  const driftBars = (drift?.checks ?? [])
    .filter((check) => check.statistic !== null)
    .map((check) => ({
      label: `${check.feature} (${check.method})`,
      value: check.statistic as number,
      status: check.status,
    }));

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-end gap-2">
        {WINDOWS.map((option) => (
          <button
            key={option}
            onClick={() => setRange(option)}
            className={`rounded-md px-3 py-1 text-xs ${
              range === option
                ? "bg-[var(--kern-accent)]/15 text-[var(--kern-accent)]"
                : "text-slate-400 hover:bg-white/5"
            }`}
          >
            last {option}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-4 gap-4">
        <Tile
          label="Requests"
          value={telemetry?.requests ?? "—"}
          sub={`${telemetry?.records ?? 0} records`}
        />
        <Tile label="P50 latency" value={formatMs(telemetry?.p50_ms)} />
        <Tile label="P95 latency" value={formatMs(telemetry?.p95_ms)} />
        <Tile label="P99 latency" value={formatMs(telemetry?.p99_ms)} />
      </div>

      <div className="grid grid-cols-2 gap-6">
        <Panel
          title="Accuracy"
          hint={`paired forecasts vs recorded outcomes · ${performance?.model_version ?? ""}`}
        >
          <div className="flex items-center gap-8 py-2">
            <div>
              <div className="text-xs uppercase tracking-widest text-slate-400">MAE</div>
              <div className="text-xl font-semibold text-white">
                {formatMw(performance?.mae)}
              </div>
            </div>
            <div>
              <div className="text-xs uppercase tracking-widest text-slate-400">RMSE</div>
              <div className="text-xl font-semibold text-white">
                {formatMw(performance?.rmse)}
              </div>
            </div>
            <div>
              <div className="text-xs uppercase tracking-widest text-slate-400">samples</div>
              <div className="text-xl font-semibold text-white">{performance?.samples ?? "—"}</div>
            </div>
          </div>
        </Panel>

        <Panel
          title="Telemetry health"
          hint="best-effort queue: drops are observable, never silent"
        >
          <ul className="flex flex-col gap-1 text-sm text-slate-300">
            <li>
              dropped events:{" "}
              <span className={telemetry && telemetry.dropped_events > 0 ? "text-amber-300" : "text-white"}>
                {telemetry?.dropped_events ?? "—"}
              </span>
            </li>
            <li>failed writes: {telemetry?.failed_events ?? "—"}</li>
            <li>
              last flush:{" "}
              {telemetry?.last_flush_at
                ? new Date(telemetry.last_flush_at).toLocaleTimeString()
                : "—"}
            </li>
          </ul>
        </Panel>
      </div>

      <Panel
        title="Feature drift"
        hint={`PSI and KS statistics per feature · window ${drift?.window ?? window} · sample ${drift?.sample_size ?? 0}`}
        actions={drift ? <Badge value={drift.status} /> : undefined}
      >
        {driftBars.length === 0 ? (
          <p className="text-sm text-slate-400">
            No drift statistics in this window yet — send some forecasts first.
          </p>
        ) : (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={driftBars} margin={{ top: 8, right: 8, left: 0, bottom: 8 }}>
                <XAxis dataKey="label" stroke="#64748b" fontSize={10} interval={0} angle={-25} textAnchor="end" height={60} />
                <YAxis stroke="#64748b" fontSize={11} />
                <Tooltip
                  contentStyle={{ background: "#101820", border: "1px solid #1c2833", borderRadius: 8 }}
                  formatter={(value, _name, entry) => [
                    Number(value).toFixed(4),
                    (entry as { payload?: { status?: string } }).payload?.status ?? "status",
                  ]}
                />
                <Bar dataKey="value" radius={[4, 4, 0, 0]}>
                  {driftBars.map((bar) => (
                    <Cell key={bar.label} fill={STATUS_FILL[bar.status] ?? "#475569"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </Panel>
    </div>
  );
}
