import { useEffect, useState } from "react";
import {
  Brush,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RefreshCw } from "lucide-react";
import { extractApiError, harApi } from "../api/client";
import type {
  DatasetSummaryResponse,
  SensorPlotResponse,
  SensorsListResponse,
} from "../types/api";
import { ErrorBanner, LoadingPanel, MetricCard } from "../components/StatusViews";

export function SensorVisualizationPage({
  summary,
}: {
  summary: DatasetSummaryResponse | null;
}) {
  const [sensors, setSensors] = useState<SensorsListResponse | null>(null);
  const [sessionId, setSessionId] = useState("S1-ADL1");
  const [channel, setChannel] = useState("InertialMeasurementUnit BACK accX");
  const [activityFilter, setActivityFilter] = useState("All");
  const [maxPoints, setMaxPoints] = useState(500);
  const [plotData, setPlotData] = useState<SensorPlotResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void harApi
      .getSensors()
      .then((res) => setSensors(res))
      .catch(() => {});
  }, []);

  const fetchPlot = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await harApi.getSensorPlot({
        session_id: sessionId,
        channel,
        target_track: "Locomotion",
        activity_filter: activityFilter === "All" ? undefined : activityFilter,
        max_points: maxPoints,
      });
      setPlotData(res);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void fetchPlot();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, channel, activityFilter, maxPoints]);

  const sessions = summary?.sessions.map((s) => s.session_id) ?? ["S1-ADL1"];
  const channelOptions =
    sensors?.channels.filter((c) => c.name !== "MILLISEC").map((c) => c.name) ?? [
      "InertialMeasurementUnit BACK accX",
    ];
  const activities = ["All", "Stand", "Walk", "Sit", "Lie", "Null / Unlabeled"];

  return (
    <div className="space-y-6">
      {/* Controls */}
      <section className="rounded-xl border border-studio-border bg-studio-surface p-4">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-5">
          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Participant / Session
            </label>
            <select
              value={sessionId}
              onChange={(e) => setSessionId(e.target.value)}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {sessions.map((sid) => (
                <option key={sid} value={sid}>
                  {sid}
                </option>
              ))}
            </select>
          </div>

          <div className="xl:col-span-2">
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Sensor Channel ({channelOptions.length} channels)
            </label>
            <select
              value={channel}
              onChange={(e) => setChannel(e.target.value)}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {channelOptions.map((ch) => (
                <option key={ch} value={ch}>
                  {ch}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Activity Filter
            </label>
            <select
              value={activityFilter}
              onChange={(e) => setActivityFilter(e.target.value)}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              {activities.map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Resolution (Max Points)
            </label>
            <div className="flex gap-2">
              <select
                value={maxPoints}
                onChange={(e) => setMaxPoints(Number(e.target.value))}
                className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value={300}>300 pts</option>
                <option value={500}>500 pts</option>
                <option value={1000}>1,000 pts</option>
                <option value={1500}>1,500 pts</option>
              </select>
              <button
                type="button"
                onClick={fetchPlot}
                className="rounded-lg border border-studio-border bg-studio-card px-3 text-cyan-300 hover:border-cyan-400"
                title="Refresh signal"
              >
                <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
              </button>
            </div>
          </div>
        </div>
      </section>

      {error && <ErrorBanner message={error} onRetry={fetchPlot} />}
      {loading && !plotData && <LoadingPanel title="Loading real sensor waveform..." />}

      {plotData && (
        <>
          {/* Signal Statistics */}
          <section className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
            <MetricCard
              label="Mean"
              value={plotData.stats.mean ?? "N/A"}
              subtext={plotData.stats.unit}
              accent="cyan"
            />
            <MetricCard
              label="Std Dev"
              value={plotData.stats.std ?? "N/A"}
              subtext={`Var: ${plotData.stats.variance ?? "N/A"}`}
              accent="blue"
            />
            <MetricCard
              label="Min"
              value={plotData.stats.min ?? "N/A"}
              subtext={plotData.stats.unit}
              accent="blue"
            />
            <MetricCard
              label="Max"
              value={plotData.stats.max ?? "N/A"}
              subtext={`Range: ${plotData.stats.value_range ?? "N/A"}`}
              accent="cyan"
            />
            <MetricCard
              label="Median"
              value={plotData.stats.median ?? "N/A"}
              subtext={`${plotData.stats.valid_count.toLocaleString()} valid samples`}
              accent="emerald"
            />
            <MetricCard
              label="Missing"
              value={`${plotData.stats.missing_pct}%`}
              subtext={`${plotData.stats.missing_count.toLocaleString()} NaNs`}
              accent="amber"
            />
          </section>

          {/* Time-Series Chart with Brush Zoom/Pan */}
          <section className="rounded-xl border border-studio-border bg-studio-card p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-100">
                  {plotData.channel} · {plotData.session_id}
                </h3>
                <p className="mt-0.5 text-xs text-studio-muted">
                  Drag the bottom brush handles to zoom and pan along the {plotData.total_matching_samples.toLocaleString()} matching sensor samples
                  {plotData.downsampled ? ` (uniformly decimated to ${plotData.points.length} plotted points).` : "."}
                </p>
              </div>
              <span className="rounded-md border border-cyan-500/30 bg-cyan-500/10 px-2.5 py-1 font-mono text-xs text-cyan-300">
                Unit: {plotData.stats.unit}
              </span>
            </div>

            <div className="mt-4 h-[420px]">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={plotData.points}
                  margin={{ top: 10, right: 20, left: 4, bottom: 16 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                  <XAxis
                    dataKey="time_sec"
                    stroke="#94a3b8"
                    fontSize={11}
                    tickFormatter={(v) => `${v}s`}
                  />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#1e2d4a",
                      color: "#e2e8f0",
                      fontSize: "12px",
                    }}
                    labelFormatter={(label, payload) => {
                      const pt = payload?.[0]?.payload;
                      return pt
                        ? `Time: ${label}s · Activity: ${pt.activity_name}`
                        : `Time: ${label}s`;
                    }}
                  />
                  <Line
                    type="monotone"
                    dataKey="value"
                    stroke="#06b6d4"
                    strokeWidth={1.75}
                    dot={false}
                    connectNulls={false}
                    name={plotData.channel}
                  />
                  <Brush
                    dataKey="time_sec"
                    height={28}
                    stroke="#3b82f6"
                    fill="#0d1424"
                    tickFormatter={(v) => `${v}s`}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
