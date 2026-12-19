import type { ReactNode } from "react";

/** A titled panel; the one container shape used across all views. */
export function Panel({
  title,
  hint,
  actions,
  children,
}: {
  title: string;
  hint?: string;
  actions?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="rounded-lg border border-[var(--kern-border)] bg-[var(--kern-panel)]">
      <header className="flex items-start justify-between gap-4 border-b border-[var(--kern-border)] px-4 py-3">
        <div>
          <h2 className="text-sm font-semibold text-white">{title}</h2>
          {hint && <p className="mt-0.5 text-xs text-slate-400">{hint}</p>}
        </div>
        {actions}
      </header>
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Tile({
  label,
  value,
  sub,
}: {
  label: string;
  value: ReactNode;
  sub?: string;
}) {
  return (
    <div className="rounded-lg border border-[var(--kern-border)] bg-[var(--kern-panel)] px-4 py-3">
      <div className="text-xs uppercase tracking-widest text-slate-400">{label}</div>
      <div className="mt-1 text-xl font-semibold text-white">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-slate-400">{sub}</div>}
    </div>
  );
}

const STATUS_COLORS: Record<string, string> = {
  pass: "bg-emerald-500/15 text-emerald-300",
  ok: "bg-emerald-500/15 text-emerald-300",
  production: "bg-emerald-500/15 text-emerald-300",
  resolved: "bg-slate-500/15 text-slate-300",
  warn: "bg-amber-500/15 text-amber-300",
  warning: "bg-amber-500/15 text-amber-300",
  candidate: "bg-sky-500/15 text-sky-300",
  open: "bg-rose-500/15 text-rose-300",
  fail: "bg-rose-500/15 text-rose-300",
  critical: "bg-rose-500/15 text-rose-300",
  insufficient_data: "bg-slate-500/15 text-slate-400",
  inconclusive: "bg-slate-500/15 text-slate-400",
};

/** Pill for a backend status/stage/severity/verdict word. */
export function Badge({ value }: { value: string }) {
  const cls = STATUS_COLORS[value] ?? "bg-slate-500/15 text-slate-300";
  return (
    <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${cls}`}>{value}</span>
  );
}

/** Renders a 409-style policy rejection: message plus decision reasons. */
export function ActionResult({ outcome }: { outcome: { ok: boolean; status: number; message: string; reasons?: string[] } | null }) {
  if (!outcome) return null;
  return (
    <div
      className={`rounded-md border p-3 text-sm ${
        outcome.ok
          ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
          : "border-rose-500/30 bg-rose-500/10 text-rose-200"
      }`}
    >
      <div className="font-medium">
        {outcome.ok ? "accepted" : `rejected (HTTP ${outcome.status})`}: {outcome.message}
      </div>
      {outcome.reasons && outcome.reasons.length > 0 && (
        <ul className="mt-1 list-inside list-disc text-xs opacity-80">
          {outcome.reasons.map((reason) => (
            <li key={reason}>{reason}</li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function formatMw(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${value.toLocaleString("en-US", { maximumFractionDigits: 0 })} MW`;
}

export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined) return "—";
  return `${value.toLocaleString("en-US", { maximumFractionDigits: 1 })} ms`;
}
