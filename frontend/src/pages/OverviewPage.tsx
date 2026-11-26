import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowRight, CheckCircle2, Info, ShieldCheck } from "lucide-react";
import type { DatasetSummaryResponse, ModelsResultsResponse } from "../types/api";
import type { PageId } from "../components/Layout";
import { EmptyState, ErrorBanner, LoadingPanel, MetricCard } from "../components/StatusViews";

const BAR_COLORS = ["#06b6d4", "#3b82f6", "#0ea5e9", "#6366f1", "#14b8a6", "#64748b"];

export function OverviewPage({
  summary,
  loading,
  error,
  onRetry,
  modelResults,
  onNavigate,
}: {
  summary: DatasetSummaryResponse | null;
  loading: boolean;
  error: string | null;
  onRetry: () => void;
  modelResults: ModelsResultsResponse | null;
  onNavigate: (page: PageId) => void;
}) {
  if (loading && !summary) {
    return (
      <LoadingPanel
        title="Inspecting OPPORTUNITY++ sensor dataset..."
        subtitle="Computing real row counts, missing values, and activity distributions across all recording sessions."
      />
    );
  }
  if (error && !summary) {
    return <ErrorBanner message={error} onRetry={onRetry} />;
  }
  if (!summary) return null;

  const locoDist = (summary.activity_distribution["Locomotion"] ?? []).map((d) => ({
    name: d.label_name,
    count: d.count,
    percentage: d.percentage,
  }));

  const hlDist = (summary.activity_distribution["HL_Activity"] ?? []).map((d) => ({
    name: d.label_name,
    count: d.count,
    percentage: d.percentage,
  }));

  const trainedEntries = modelResults ? Object.values(modelResults.results) : [];

  return (
    <div className="space-y-6">
      {/* Intro banner */}
      <section className="rounded-xl border border-studio-border bg-studio-surface p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-3xl space-y-2">
            <div className="inline-flex items-center gap-2 rounded-full border border-cyan-500/30 bg-cyan-500/10 px-3 py-1 text-xs font-medium text-cyan-300">
              <ShieldCheck className="h-3.5 w-3.5" />
              Leakage-Free Statistical Machine Learning Platform
            </div>
            <h2 className="text-xl font-semibold text-slate-100">
              {summary.dataset_name}
            </h2>
            <p className="text-sm leading-relaxed text-slate-300">
              Explore multimodal wearable IMU, accelerometer, object sensor, and ambient reed-switch
              streams recorded at {summary.sampling_rate_hz} Hz. Inspect raw signals, engineer
              sliding-window time-domain statistics, train and compare four classical classifiers
              with participant/session-aware splits, and evaluate resilience to synthetic MCAR
              sensor dropouts.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => onNavigate("recognition")}
              className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-medium text-slate-950 hover:bg-cyan-400"
            >
              Train Classifiers
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              type="button"
              onClick={() => onNavigate("sensors")}
              className="inline-flex items-center gap-2 rounded-lg border border-studio-border bg-studio-card px-4 py-2 text-sm font-medium text-slate-200 hover:border-cyan-500/40"
            >
              Visualize Signals
            </button>
          </div>
        </div>
      </section>

      {/* Primary KPI cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-5">
        <MetricCard
          label="Total Sensor Samples"
          value={summary.total_rows.toLocaleString()}
          subtext={`${summary.sensor_files_count} sessions · ${summary.total_size_mb.toLocaleString()} MB total`}
          accent="cyan"
        />
        <MetricCard
          label="Sensor Channels"
          value={summary.sensor_channels_count}
          subtext={`${summary.annotation_columns_count} annotation tracks`}
          accent="blue"
        />
        <MetricCard
          label="Activity Classes"
          value={summary.activity_classes_count}
          subtext={`Primary target: ${summary.primary_target}`}
          accent="emerald"
        />
        <MetricCard
          label="Participants"
          value={summary.participants.length}
          subtext={summary.participants.join(", ")}
          accent="blue"
        />
        <MetricCard
          label="Natural Missingness"
          value={`${summary.overall_missing_pct}%`}
          subtext={`${summary.total_missing_sensor_cells.toLocaleString()} NaN sensor cells`}
          accent="amber"
        />
      </section>

      {/* Target rationale & format metadata */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-100">
            <Info className="h-4 w-4 text-cyan-400" />
            Target Selection & Leakage Controls
          </div>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            {summary.target_selection_rationale}
          </p>
          <div className="mt-4 space-y-2 border-t border-studio-border pt-3 text-xs">
            <p className="font-medium text-slate-200">Excluded Leakage Columns:</p>
            <div className="flex flex-wrap gap-1.5">
              {summary.leakage_columns.map((col) => (
                <span
                  key={col}
                  className="rounded border border-rose-500/30 bg-rose-500/10 px-2 py-0.5 font-mono text-[11px] text-rose-300"
                >
                  {col}
                </span>
              ))}
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Dataset Format & Session Coverage
          </h3>
          <p className="mt-2 text-xs leading-relaxed text-slate-300">
            {summary.format_description}
          </p>
          <div className="mt-4 grid grid-cols-2 gap-3 text-xs">
            <div className="rounded-lg border border-studio-border bg-studio-surface p-3">
              <p className="text-studio-muted">Default Wearable Channels</p>
              <p className="mt-1 text-lg font-semibold text-cyan-300">
                {summary.default_sensor_channels.length} channels
              </p>
              <p className="text-[11px] text-slate-400">HIP, BACK, RUA, RLA, LUA, LLA</p>
            </div>
            <div className="rounded-lg border border-studio-border bg-studio-surface p-3">
              <p className="text-studio-muted">Total Dataset Files</p>
              <p className="mt-1 text-lg font-semibold text-blue-300">
                {summary.total_files} files
              </p>
              <p className="text-[11px] text-slate-400">.txt, .csv, .avi, .srt</p>
            </div>
          </div>
        </div>
      </section>

      {/* Activity Distribution Charts */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Locomotion Activity Distribution (All 24 Sessions)
          </h3>
          <p className="mt-1 text-xs text-studio-muted">
            Sample counts across primary locomotion classes including Null / Unlabeled segments.
          </p>
          <div className="mt-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={locoDist} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#1e2d4a",
                    color: "#e2e8f0",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {locoDist.map((entry, idx) => (
                    <Cell key={entry.name} fill={BAR_COLORS[idx % BAR_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            High-Level Activity Distribution (ADL Sessions)
          </h3>
          <p className="mt-1 text-xs text-studio-muted">
            Daily living episode annotations (HL_Activity track).
          </p>
          <div className="mt-4 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={hlDist} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={11} />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#1e2d4a",
                    color: "#e2e8f0",
                    fontSize: "12px",
                  }}
                />
                <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                  {hlDist.map((entry, idx) => (
                    <Cell key={entry.name} fill={BAR_COLORS[(idx + 1) % BAR_COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Trained Models Summary */}
      <section className="rounded-xl border border-studio-border bg-studio-card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-100">
              Trained Classifier Benchmark Summary
            </h3>
            <p className="mt-1 text-xs text-studio-muted">
              Real persisted model evaluations from local joblib artifacts.
            </p>
          </div>
          {modelResults?.best_model && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
              <CheckCircle2 className="h-3.5 w-3.5" />
              Best by Macro F1: {modelResults.best_model}
            </span>
          )}
        </div>

        {trainedEntries.length === 0 ? (
          <div className="mt-4">
            <EmptyState
              title="No models trained yet"
              description="Navigate to Activity Recognition to train Decision Tree, Random Forest, SVM, or KNN on real OPPORTUNITY++ windows."
              action={
                <button
                  type="button"
                  onClick={() => onNavigate("recognition")}
                  className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
                >
                  Go to Activity Recognition
                </button>
              }
            />
          </div>
        ) : (
          <div className="studio-table-wrap mt-4 rounded-lg border border-studio-border">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-studio-border text-studio-muted">
                <tr>
                  <th className="px-4 py-3 font-medium">Algorithm</th>
                  <th className="px-4 py-3 font-medium">Target</th>
                  <th className="px-4 py-3 font-medium">Split</th>
                  <th className="px-4 py-3 font-medium">Accuracy</th>
                  <th className="px-4 py-3 font-medium">Macro F1</th>
                  <th className="px-4 py-3 font-medium">Weighted F1</th>
                  <th className="px-4 py-3 font-medium">Time</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-border/60">
                {trainedEntries.map((m) => (
                  <tr key={m.algorithm} className="hover:bg-slate-800/40">
                    <td className="px-4 py-3 font-medium text-slate-100">{m.display_name}</td>
                    <td className="px-4 py-3 text-slate-300">{m.target}</td>
                    <td className="px-4 py-3 text-slate-400">{m.split_strategy}</td>
                    <td className="px-4 py-3 font-mono text-cyan-300 tabular-nums">
                      {(m.accuracy * 100).toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 font-mono text-emerald-300 tabular-nums">
                      {(m.f1_macro * 100).toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 font-mono text-blue-300 tabular-nums">
                      {(m.f1_weighted * 100).toFixed(2)}%
                    </td>
                    <td className="px-4 py-3 font-mono text-slate-400 tabular-nums">
                      {m.training_time_sec}s
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
