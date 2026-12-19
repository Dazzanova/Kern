import { useCallback, useEffect, useState } from "react";
import { api, getToken } from "../api";
import { ActionResult, Badge, formatMw, Panel } from "../components/ui";
import type { ActionOutcome, CanaryReport, CanaryState, ModelVersion, ShadowReport, ShadowState } from "../types";

/** The registry table plus the gated rollout actions for one selected version. */
export default function Rollout() {
  const [versions, setVersions] = useState<ModelVersion[]>([]);
  const [selected, setSelected] = useState<string | null>(null);
  const [shadow, setShadow] = useState<ShadowState | null>(null);
  const [shadowReport, setShadowReport] = useState<ShadowReport | null>(null);
  const [canary, setCanary] = useState<CanaryState | null>(null);
  const [canaryReport, setCanaryReport] = useState<CanaryReport | null>(null);
  const [fraction, setFraction] = useState(0.2);
  const [force, setForce] = useState(false);
  const [outcome, setOutcome] = useState<ActionOutcome | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(() => {
    api
      .models()
      .then((body) => {
        setVersions(body.versions);
        if (!body.versions.some((version) => version.version === selected)) {
          const first = body.versions.find((v) => v.stage !== "production");
          setSelected(first?.version ?? body.versions[0]?.version ?? null);
        }
      })
      .catch(() => setError("could not load the model registry"));
    api.shadow().then(setShadow).catch(() => setShadow(null));
    api.canary().then(setCanary).catch(() => setCanary(null));
    api.shadowReport("24h").then(setShadowReport).catch(() => setShadowReport(null));
    api.canaryReport("24h").then(setCanaryReport).catch(() => setCanaryReport(null));
  }, [selected]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const act = async (action: () => Promise<ActionOutcome>) => {
    setOutcome(null);
    try {
      setOutcome(await action());
      refresh();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "action failed");
    }
  };

  const modelName = versions[0]?.name ?? "load-forecast";
  const hasToken = Boolean(getToken());

  return (
    <div className="flex flex-col gap-6">
      <Panel
        title="Model registry"
        hint="Versions known to the serving API. Select one to roll it out."
      >
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-[var(--kern-border)] text-left text-xs uppercase tracking-wide text-slate-400">
                <th className="py-2 pr-4">version</th>
                <th className="py-2 pr-4">stage</th>
                <th className="py-2 pr-4">holdout MAE</th>
                <th className="py-2 pr-4">holdout RMSE</th>
                <th className="py-2 pr-4">created</th>
                <th className="py-2" />
              </tr>
            </thead>
            <tbody>
              {versions.map((version) => (
                <tr
                  key={version.version}
                  onClick={() => setSelected(version.version)}
                  className={`cursor-pointer border-b border-[var(--kern-border)]/50 ${
                    selected === version.version ? "bg-[var(--kern-accent)]/5" : ""
                  }`}
                >
                  <td className="py-2 pr-4 font-mono text-white">{version.version}</td>
                  <td className="py-2 pr-4">
                    <Badge value={version.stage} />
                  </td>
                  <td className="py-2 pr-4">{formatMw(version.metrics?.mae)}</td>
                  <td className="py-2 pr-4">{formatMw(version.metrics?.rmse)}</td>
                  <td className="py-2 pr-4 text-slate-400">
                    {new Date(version.created_at).toLocaleString()}
                  </td>
                  <td className="py-2 text-right">
                    {version.version === selected && (
                      <span className="text-xs text-[var(--kern-accent)]">selected</span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <Panel
        title={`Rollout actions${selected ? ` · ${selected}` : ""}`}
        hint="Every action is policy-checked; rejections come back with reasons."
      >
        {!hasToken && (
          <p className="mb-3 text-sm text-amber-300">
            Set an operator token first (top right) — mutating endpoints require it.
          </p>
        )}
        {error && <p className="mb-3 text-sm text-rose-300">{error}</p>}
        <div className="flex flex-wrap items-center gap-3">
          <button
            disabled={!hasToken || !selected}
            onClick={() => act(() => api.promote(modelName, selected!, force))}
            className="rounded-md bg-emerald-500/15 px-4 py-2 text-sm font-medium text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-40"
          >
            Promote
          </button>
          <label className="flex items-center gap-1.5 text-xs text-slate-400">
            <input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
            force (recorded as forced)
          </label>
          <button
            disabled={!hasToken || !selected}
            onClick={() => act(() => api.attachShadow(modelName, selected!))}
            className="rounded-md bg-sky-500/15 px-4 py-2 text-sm font-medium text-sky-300 hover:bg-sky-500/25 disabled:opacity-40"
          >
            Attach shadow
          </button>
          <button
            disabled={!hasToken || !selected}
            onClick={() => act(() => api.attachCanary(modelName, selected!, fraction))}
            className="rounded-md bg-violet-500/15 px-4 py-2 text-sm font-medium text-violet-300 hover:bg-violet-500/25 disabled:opacity-40"
          >
            Attach canary
          </button>
          <input
            type="number"
            min={0.01}
            max={0.99}
            step={0.05}
            value={fraction}
            onChange={(e) => setFraction(Number(e.target.value))}
            className="w-20 rounded-md border border-[var(--kern-border)] bg-[var(--kern-bg)] px-2 py-1.5 text-sm text-white outline-none focus:border-[var(--kern-accent)]"
          />
          <button
            disabled={!hasToken}
            onClick={() => act(() => api.rollback())}
            className="rounded-md bg-rose-500/15 px-4 py-2 text-sm font-medium text-rose-300 hover:bg-rose-500/25 disabled:opacity-40"
          >
            Rollback production
          </button>
          <button
            disabled={!hasToken}
            onClick={() => act(() => api.evaluate())}
            className="rounded-md bg-slate-500/15 px-4 py-2 text-sm font-medium text-slate-300 hover:bg-slate-500/25 disabled:opacity-40"
          >
            Run evaluation cycle
          </button>
        </div>
        <div className="mt-4">
          <ActionResult outcome={outcome} />
        </div>
      </Panel>

      <div className="grid grid-cols-2 gap-6">
        <Panel
          title="Shadow"
          hint={shadow?.shadow_version ? `mirroring traffic to ${shadow.shadow_version}` : "not assigned"}
          actions={
            shadow?.shadow_version ? (
              <button
                disabled={!hasToken}
                onClick={() => act(() => api.detachShadow())}
                className="rounded-md border border-[var(--kern-border)] px-3 py-1 text-xs text-slate-300 hover:bg-white/5 disabled:opacity-40"
              >
                detach
              </button>
            ) : undefined
          }
        >
          {shadowReport ? (
            <ul className="flex flex-col gap-1 text-sm">
              <li>
                verdict <Badge value={shadowReport.verdict} />
              </li>
              <li className="text-slate-300">
                paired samples: {shadowReport.paired_samples}
                {shadowReport.shadow_mae !== undefined && shadowReport.shadow_mae !== null && (
                  <> · shadow MAE {formatMw(shadowReport.shadow_mae)}</>
                )}
                {shadowReport.production_mae !== undefined &&
                  shadowReport.production_mae !== null && (
                    <> · production MAE {formatMw(shadowReport.production_mae)}</>
                  )}
              </li>
            </ul>
          ) : (
            <p className="text-sm text-slate-400">No report yet.</p>
          )}
        </Panel>

        <Panel
          title="Canary"
          hint={
            canary?.canary_version
              ? `${Math.round((canary.fraction ?? 0) * 100)}% of traffic to ${canary.canary_version}`
              : "not assigned"
          }
          actions={
            canary?.canary_version ? (
              <button
                disabled={!hasToken}
                onClick={() => act(() => api.detachCanary())}
                className="rounded-md border border-[var(--kern-border)] px-3 py-1 text-xs text-slate-300 hover:bg-white/5 disabled:opacity-40"
              >
                detach
              </button>
            ) : undefined
          }
        >
          {canaryReport ? (
            <ul className="flex flex-col gap-1 text-sm">
              <li>
                verdict <Badge value={canaryReport.verdict} />
              </li>
              <li className="text-slate-300">
                served: {canaryReport.served?.production ?? 0} production ·{" "}
                {canaryReport.served?.canary ?? 0} canary
              </li>
              <li className="text-slate-300">
                canary MAE {formatMw(canaryReport.canary?.mae)} · production MAE{" "}
                {formatMw(canaryReport.production?.mae)}
              </li>
            </ul>
          ) : (
            <p className="text-sm text-slate-400">No report yet.</p>
          )}
        </Panel>
      </div>
    </div>
  );
}
