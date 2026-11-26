import type { ReactNode } from "react";
import { AlertTriangle, Database, Loader2 } from "lucide-react";

export function LoadingPanel({
  title = "Loading data from backend...",
  subtitle,
}: {
  title?: string;
  subtitle?: string;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-studio-border bg-studio-surface/70 p-12 text-center">
      <Loader2 className="h-8 w-8 animate-spin text-cyan-400" />
      <p className="mt-4 text-sm font-medium text-slate-200">{title}</p>
      {subtitle && <p className="mt-1 text-xs text-studio-muted">{subtitle}</p>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onRetry,
}: {
  message: string;
  onRetry?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex flex-wrap items-start justify-between gap-4 rounded-xl border border-rose-500/40 bg-rose-950/30 p-4 text-rose-200"
    >
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
        <div>
          <p className="text-sm font-semibold">Operation Error</p>
          <p className="mt-1 text-xs leading-relaxed text-rose-200/90">{message}</p>
        </div>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="rounded-lg border border-rose-400/40 bg-rose-900/40 px-3 py-1.5 text-xs font-medium text-rose-100 hover:bg-rose-800/50"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-studio-border bg-studio-surface/40 p-10 text-center">
      <Database className="h-8 w-8 text-slate-500" />
      <h3 className="mt-3 text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-studio-muted">{description}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export function MetricCard({
  label,
  value,
  subtext,
  accent = "cyan",
}: {
  label: string;
  value: string | number;
  subtext?: string;
  accent?: "cyan" | "blue" | "emerald" | "amber";
}) {
  const accentClasses = {
    cyan: "border-cyan-500/25 text-cyan-400",
    blue: "border-blue-500/25 text-blue-400",
    emerald: "border-emerald-500/25 text-emerald-400",
    amber: "border-amber-500/25 text-amber-400",
  }[accent];

  return (
    <div className={`rounded-xl border bg-studio-card/90 p-4 ${accentClasses.split(" ")[0]}`}>
      <p className="text-xs font-medium uppercase tracking-wider text-studio-muted">
        {label}
      </p>
      <p className={`mt-2 text-2xl font-semibold tabular-nums ${accentClasses.split(" ")[1]}`}>
        {value}
      </p>
      {subtext && <p className="mt-1 text-xs text-slate-400">{subtext}</p>}
    </div>
  );
}
