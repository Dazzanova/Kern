import { useState, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import { getToken, setToken } from "../api";

const NAV = [
  { to: "/", label: "Overview" },
  { to: "/rollout", label: "Rollout console" },
  { to: "/monitoring", label: "Monitoring" },
  { to: "/incidents", label: "Incidents" },
];

export default function Layout({ children }: { children: ReactNode }) {
  const [token, setTokenState] = useState(getToken());
  const [draft, setDraft] = useState("");
  const [open, setOpen] = useState(false);

  const save = () => {
    setToken(draft.trim());
    setTokenState(draft.trim());
    setDraft("");
    setOpen(false);
  };

  return (
    <div className="flex min-h-full">
      <aside className="w-60 shrink-0 border-r border-[var(--kern-border)] bg-[var(--kern-panel)] px-4 py-6">
        <div className="mb-8">
          <div className="text-lg font-semibold tracking-tight text-white">Kern</div>
          <div className="text-xs uppercase tracking-widest text-slate-400">
            Model operations
          </div>
        </div>
        <nav className="flex flex-col gap-1">
          {NAV.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.to === "/"}
              className={({ isActive }) =>
                `rounded-md px-3 py-2 text-sm transition-colors ${
                  isActive
                    ? "bg-[var(--kern-accent)]/10 font-medium text-[var(--kern-accent)]"
                    : "text-slate-300 hover:bg-white/5 hover:text-white"
                }`
              }
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
        <div className="mt-auto pt-8">
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="text-xs text-slate-400 hover:text-white"
          >
            OpenAPI docs ↗
          </a>
        </div>
      </aside>
      <main className="min-w-0 flex-1 px-8 py-6">
        <div className="mb-6 flex items-center justify-end gap-3">
          <span className="text-xs text-slate-400">
            {token ? "operator token active" : "read-only: set a token to mutate"}
          </span>
          <button
            onClick={() => setOpen(!open)}
            className="rounded-md border border-[var(--kern-border)] px-3 py-1.5 text-xs text-slate-300 hover:bg-white/5"
          >
            {token ? "Change token" : "Set API token"}
          </button>
        </div>
        {open && (
          <div className="mb-6 flex items-center gap-2 rounded-lg border border-[var(--kern-border)] bg-[var(--kern-panel)] p-3">
            <input
              type="password"
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              placeholder="KERN_API_TOKEN value"
              className="flex-1 rounded-md border border-[var(--kern-border)] bg-[var(--kern-bg)] px-3 py-1.5 text-sm outline-none focus:border-[var(--kern-accent)]"
            />
            <button
              onClick={save}
              className="rounded-md bg-[var(--kern-accent)]/15 px-3 py-1.5 text-sm font-medium text-[var(--kern-accent)] hover:bg-[var(--kern-accent)]/25"
            >
              Save
            </button>
            {token && (
              <button
                onClick={() => {
                  setToken("");
                  setTokenState("");
                }}
                className="rounded-md px-3 py-1.5 text-sm text-slate-400 hover:text-white"
              >
                Clear
              </button>
            )}
          </div>
        )}
        {children}
      </main>
    </div>
  );
}
