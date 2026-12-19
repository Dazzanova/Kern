import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { Badge, Panel } from "../components/ui";
import type { Incident } from "../types";

const FILTERS = ["open", "resolved", "all"] as const;

/** The incident feed: what the scheduled cycle found, deduplicated per key. */
export default function Incidents() {
  const [filter, setFilter] = useState<(typeof FILTERS)[number]>("open");
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(() => {
    setLoading(true);
    api
      .incidents(filter, 200)
      .then((body) => setIncidents(body.incidents))
      .catch(() => setIncidents([]))
      .finally(() => setLoading(false));
  }, [filter]);

  useEffect(() => {
    refresh();
    const timer = window.setInterval(refresh, 30_000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center justify-end gap-2">
        {FILTERS.map((option) => (
          <button
            key={option}
            onClick={() => setFilter(option)}
            className={`rounded-md px-3 py-1 text-xs ${
              filter === option
                ? "bg-[var(--kern-accent)]/15 text-[var(--kern-accent)]"
                : "text-slate-400 hover:bg-white/5"
            }`}
          >
            {option}
          </button>
        ))}
      </div>

      <Panel
        title="Incidents"
        hint="opened by the evaluation cycle when quality, drift, or performance checks fail"
      >
        {loading && incidents.length === 0 ? (
          <p className="text-sm text-slate-400">loading…</p>
        ) : incidents.length === 0 ? (
          <p className="text-sm text-slate-400">Nothing here — checks are passing.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-[var(--kern-border)] text-left text-xs uppercase tracking-wide text-slate-400">
                  <th className="py-2 pr-4">severity</th>
                  <th className="py-2 pr-4">status</th>
                  <th className="py-2 pr-4">kind</th>
                  <th className="py-2 pr-4">summary</th>
                  <th className="py-2 pr-4">model</th>
                  <th className="py-2">last seen</th>
                </tr>
              </thead>
              <tbody>
                {incidents.map((incident) => (
                  <tr key={incident.id} className="border-b border-[var(--kern-border)]/50">
                    <td className="py-2 pr-4">
                      <Badge value={incident.severity} />
                    </td>
                    <td className="py-2 pr-4">
                      <Badge value={incident.status} />
                    </td>
                    <td className="py-2 pr-4 text-slate-300">{incident.kind}</td>
                    <td className="max-w-sm py-2 pr-4 text-white">{incident.summary}</td>
                    <td className="py-2 pr-4 font-mono text-xs text-slate-400">
                      {incident.model_version}
                    </td>
                    <td className="py-2 text-xs text-slate-400">
                      {new Date(incident.last_seen).toLocaleString()}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
