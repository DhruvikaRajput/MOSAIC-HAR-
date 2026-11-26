import { useEffect, useState } from "react";
import { Search, ChevronLeft, ChevronRight } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { extractApiError, harApi } from "../api/client";
import type { DatasetPreviewResponse, DatasetSummaryResponse } from "../types/api";
import { ErrorBanner, LoadingPanel } from "../components/StatusViews";

export function DatasetExplorerPage({
  summary,
}: {
  summary: DatasetSummaryResponse | null;
}) {
  const [sessionId, setSessionId] = useState("S1-ADL1");
  const [activityFilter, setActivityFilter] = useState("All");
  const [categoryFilter, setCategoryFilter] = useState("All");
  const [search, setSearch] = useState("");
  const [page, setPage] = useState(1);
  const [preview, setPreview] = useState<DatasetPreviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<"records" | "stats" | "missing">("records");

  const loadPreview = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await harApi.getDatasetPreview({
        session_id: sessionId,
        page,
        page_size: 20,
        search: search.trim(),
        activity_filter: activityFilter === "All" ? "" : activityFilter,
        target_track: "Locomotion",
        category_filter: categoryFilter,
      });
      setPreview(data);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadPreview();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, page, activityFilter, categoryFilter]);

  const sessionOptions = summary?.sessions.map((s) => s.session_id) ?? ["S1-ADL1"];
  const locomotionLabels = [
    "All",
    ...(summary?.activity_distribution["Locomotion"]?.map((a) => a.label_name) ?? [
      "Stand",
      "Walk",
      "Sit",
      "Lie",
    ]),
  ];
  const categories = [
    "All",
    "Body Accelerometer",
    "Body IMU",
    "Shoe IMU",
    "Object Sensor",
    "Ambient Reed Switch",
    "Ambient Object Accel",
    "UWB Location",
  ];

  const topMissingChart =
    summary?.missing_by_channel_top.slice(0, 12).map((c) => ({
      name: c.name.replace("InertialMeasurementUnit ", "IMU ").replace("Accelerometer ", "ACC "),
      missing_pct: c.missing_pct ?? 0,
    })) ?? [];

  const totalPages = preview
    ? Math.max(1, Math.ceil(preview.filtered_rows_count / preview.page_size))
    : 1;

  return (
    <div className="space-y-6">
      {/* Controls bar */}
      <section className="rounded-xl border border-studio-border bg-studio-surface p-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Recording Session
            </label>
            <select
              value={sessionId}
              onChange={(e) => {
                setSessionId(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {sessionOptions.map((sid) => (
                <option key={sid} value={sid}>
                  {sid}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Locomotion Activity Filter
            </label>
            <select
              value={activityFilter}
              onChange={(e) => {
                setActivityFilter(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {locomotionLabels.map((lbl) => (
                <option key={lbl} value={lbl}>
                  {lbl}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Sensor Modality Category
            </label>
            <select
              value={categoryFilter}
              onChange={(e) => {
                setCategoryFilter(e.target.value);
                setPage(1);
              }}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {categories.map((cat) => (
                <option key={cat} value={cat}>
                  {cat}
                </option>
              ))}
            </select>
          </div>

          <div className="xl:col-span-2">
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Search Column Name or Activity Label
            </label>
            <div className="flex gap-2">
              <div className="relative flex-1">
                <Search className="pointer-events-none absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
                <input
                  type="text"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      setPage(1);
                      void loadPreview();
                    }
                  }}
                  placeholder="e.g. BACK, RUA, Stand, gyro..."
                  className="w-full rounded-lg border border-studio-border bg-studio-card py-2 pl-9 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
                />
              </div>
              <button
                type="button"
                onClick={() => {
                  setPage(1);
                  void loadPreview();
                }}
                className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
              >
                Apply
              </button>
            </div>
          </div>
        </div>

        {/* Sub-tabs */}
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-studio-border pt-3">
          <div className="flex gap-2">
            {(
              [
                ["records", "Actual Records Preview"],
                ["stats", "Column Schema & Descriptive Stats"],
                ["missing", "Dataset-Wide Missingness"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                  tab === key
                    ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30"
                    : "text-slate-400 hover:bg-slate-800 hover:text-slate-200 border border-transparent"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          {preview && (
            <p className="text-xs text-studio-muted tabular-nums">
              Showing {preview.filtered_rows_count.toLocaleString()} matching rows (of{" "}
              {preview.total_rows_in_session.toLocaleString()} in {preview.session_id})
            </p>
          )}
        </div>
      </section>

      {error && <ErrorBanner message={error} onRetry={loadPreview} />}
      {loading && !preview && <LoadingPanel title="Loading session records..." />}

      {/* Tab 1: Records table */}
      {tab === "records" && preview && (
        <section className="rounded-xl border border-studio-border bg-studio-card p-4">
          <div
            tabIndex={0}
            role="region"
            aria-label="Dataset preview records"
            className="studio-table-wrap max-h-[540px] rounded-lg border border-studio-border"
          >
            <table className="w-full whitespace-nowrap text-left text-xs">
              <thead className="border-b border-studio-border text-studio-muted">
                <tr>
                  <th className="px-3 py-2.5 font-medium">Row</th>
                  {preview.columns.map((col) => (
                    <th key={col} className="px-3 py-2.5 font-medium">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-border/50 font-mono text-[11px]">
                {preview.rows.map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-800/40">
                    <td className="px-3 py-2 text-slate-500 tabular-nums">
                      {row._row_idx}
                    </td>
                    {preview.columns.map((col) => {
                      const val = row[col];
                      return (
                        <td key={col} className="px-3 py-2 tabular-nums">
                          {val === null || val === undefined ? (
                            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-300">
                              NaN
                            </span>
                          ) : (
                            <span
                              className={
                                col === "Locomotion" || col === "HL_Activity"
                                  ? "text-cyan-300 font-sans font-medium"
                                  : "text-slate-200"
                              }
                            >
                              {String(val)}
                            </span>
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 flex items-center justify-between text-xs">
            <span className="text-studio-muted">
              Page {preview.page} of {totalPages}
            </span>
            <div className="flex gap-2">
              <button
                type="button"
                disabled={page <= 1 || loading}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-surface px-3 py-1.5 text-slate-200 disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" /> Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages || loading}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-studio-border bg-studio-surface px-3 py-1.5 text-slate-200 disabled:opacity-40"
              >
                Next <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </section>
      )}

      {/* Tab 2: Column schema & descriptive stats */}
      {tab === "stats" && preview && (
        <section className="rounded-xl border border-studio-border bg-studio-card p-4">
          <div className="studio-table-wrap max-h-[540px] rounded-lg border border-studio-border">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-studio-border text-studio-muted">
                <tr>
                  <th className="px-3 py-2.5">Column Name</th>
                  <th className="px-3 py-2.5">Category</th>
                  <th className="px-3 py-2.5">Dtype</th>
                  <th className="px-3 py-2.5">Unit</th>
                  <th className="px-3 py-2.5">Missing</th>
                  <th className="px-3 py-2.5">Mean</th>
                  <th className="px-3 py-2.5">Std</th>
                  <th className="px-3 py-2.5">Min</th>
                  <th className="px-3 py-2.5">Median</th>
                  <th className="px-3 py-2.5">Max</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-border/50">
                {preview.descriptive_stats.map((col) => (
                  <tr key={col.col_index} className="hover:bg-slate-800/40">
                    <td className="px-3 py-2 font-medium text-slate-100">
                      {col.name}
                      {col.is_leakage_risk && (
                        <span className="ml-2 rounded bg-rose-500/15 px-1.5 py-0.5 text-[10px] text-rose-300">
                          Leakage Risk
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-2 text-slate-300">{col.category}</td>
                    <td className="px-3 py-2 font-mono text-slate-400">{col.dtype}</td>
                    <td className="px-3 py-2 text-slate-400">{col.unit}</td>
                    <td className="px-3 py-2 font-mono text-amber-300 tabular-nums">
                      {col.missing_pct ?? 0}%
                    </td>
                    <td className="px-3 py-2 font-mono tabular-nums">{col.mean ?? "—"}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{col.std ?? "—"}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{col.min ?? "—"}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{col.median ?? "—"}</td>
                    <td className="px-3 py-2 font-mono tabular-nums">{col.max ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Tab 3: Dataset-wide missingness analysis */}
      {tab === "missing" && summary && (
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-studio-border bg-studio-card p-5">
            <h3 className="text-sm font-semibold text-slate-100">
              Top Channels with Natural Missingness (%)
            </h3>
            <p className="mt-1 text-xs text-studio-muted">
              Measured across all {summary.total_rows.toLocaleString()} rows in 24 sessions.
            </p>
            <div className="mt-4 h-80">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={topMissingChart}
                  layout="vertical"
                  margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                  <XAxis type="number" stroke="#94a3b8" fontSize={11} unit="%" />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={170}
                    stroke="#94a3b8"
                    fontSize={10}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#1e2d4a",
                      color: "#e2e8f0",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="missing_pct" fill="#f59e0b" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-xl border border-studio-border bg-studio-card p-5">
            <h3 className="text-sm font-semibold text-slate-100">
              Session-by-Session Missingness & Row Counts
            </h3>
            <div className="studio-table-wrap mt-3 max-h-80 rounded-lg border border-studio-border">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-studio-border text-studio-muted">
                  <tr>
                    <th className="px-3 py-2">Session</th>
                    <th className="px-3 py-2">Participant</th>
                    <th className="px-3 py-2">Rows</th>
                    <th className="px-3 py-2">Missing %</th>
                    <th className="px-3 py-2">Size (MB)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-studio-border/50">
                  {summary.sessions.map((s) => (
                    <tr key={s.session_id} className="hover:bg-slate-800/40">
                      <td className="px-3 py-2 font-medium text-slate-100">{s.session_id}</td>
                      <td className="px-3 py-2 text-cyan-300">{s.participant}</td>
                      <td className="px-3 py-2 font-mono tabular-nums">
                        {s.rows.toLocaleString()}
                      </td>
                      <td className="px-3 py-2 font-mono text-amber-300 tabular-nums">
                        {s.missing_sensor_pct}%
                      </td>
                      <td className="px-3 py-2 font-mono text-slate-400 tabular-nums">
                        {s.file_size_mb}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
