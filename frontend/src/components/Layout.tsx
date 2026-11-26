import { useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  FlaskConical,
  LayoutDashboard,
  Menu,
  Radio,
  X,
} from "lucide-react";
import type { HealthResponse } from "../types/api";

export type PageId =
  | "overview"
  | "explorer"
  | "sensors"
  | "recognition"
  | "evaluation"
  | "missing"
  | "about";

interface NavItem {
  id: PageId;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItem[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "explorer", label: "Dataset Explorer", icon: Database },
  { id: "sensors", label: "Sensor Visualization", icon: Radio },
  { id: "recognition", label: "Activity Recognition", icon: Cpu },
  { id: "evaluation", label: "Model Evaluation", icon: BarChart3 },
  { id: "missing", label: "Missing Data Experiment", icon: FlaskConical },
  { id: "about", label: "About Project", icon: BookOpen },
];

export function Layout({
  activePage,
  onSelectPage,
  health,
  children,
}: {
  activePage: PageId;
  onSelectPage: (page: PageId) => void;
  health: HealthResponse | null;
  children: React.ReactNode;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const sidebarContent = (
    <div className="flex h-full flex-col justify-between bg-[#0a101d] border-r border-studio-border">
      <div>
        <div className="flex items-center gap-3 border-b border-studio-border px-5 py-5">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-400">
            <Activity className="h-5 w-5" />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-semibold tracking-tight text-slate-100">
              OPPORTUNITY++
            </p>
            <p className="truncate text-[11px] text-cyan-400/90">
              Activity Recognition Studio
            </p>
          </div>
        </div>

        <nav className="space-y-1 px-3 py-4" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onSelectPage(item.id);
                  setMobileOpen(false);
                }}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition-colors ${
                  active
                    ? "border border-cyan-500/30 bg-cyan-500/10 text-cyan-300"
                    : "border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? "text-cyan-400" : "text-slate-400"}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-studio-border p-4 text-xs">
        <div className="rounded-lg border border-studio-border bg-studio-surface/90 p-3">
          <div className="flex items-center justify-between">
            <span className="text-studio-muted">Backend API</span>
            <span
              className={`inline-flex items-center gap-1.5 font-medium ${
                health?.status === "ok"
                  ? "text-emerald-400"
                  : health
                  ? "text-amber-400"
                  : "text-rose-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  health?.status === "ok"
                    ? "bg-emerald-400"
                    : health
                    ? "bg-amber-400"
                    : "bg-rose-400"
                }`}
              />
              {health?.status === "ok" ? "Connected" : health ? "Degraded" : "Offline"}
            </span>
          </div>
          {health && (
            <div className="mt-2 space-y-1 text-[11px] text-slate-400">
              <p>Sessions: {health.sessions_detected}</p>
              <p>Trained models: {health.trained_models.length} / 4</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-dvh bg-studio-bg text-slate-100">
      {/* Desktop sidebar */}
      <aside className="hidden w-64 shrink-0 lg:block lg:sticky lg:top-0 lg:h-dvh">
        {sidebarContent}
      </aside>

      {/* Mobile drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={() => setMobileOpen(false)}
            aria-hidden="true"
          />
          <div className="relative z-10 w-64 max-w-[80vw]">{sidebarContent}</div>
        </div>
      )}

      {/* Main area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center justify-between border-b border-studio-border bg-[#070b14]/90 px-4 py-3 backdrop-blur-sm lg:px-8">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(!mobileOpen)}
              className="rounded-lg border border-studio-border p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden"
              aria-label="Toggle navigation"
            >
              {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
            <div>
              <h1 className="text-base font-semibold text-slate-100 sm:text-lg">
                {NAV_ITEMS.find((n) => n.id === activePage)?.label}
              </h1>
              <p className="hidden text-xs text-studio-muted sm:block">
                Statistical Machine Learning Workbench · Wearable & Ambient Sensor HAR
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2 text-xs text-studio-muted">
            <span className="rounded-md border border-studio-border bg-studio-surface px-2.5 py-1 font-mono text-[11px] text-cyan-300">
              30 Hz · CPU Pipeline
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6 lg:p-8">
          {children}
        </main>
      </div>
    </div>
  );
}
