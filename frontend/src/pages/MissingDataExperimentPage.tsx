import { useState } from "react";
import { FlaskConical, Loader2, Play, ShieldAlert } from "lucide-react";
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { extractApiError, harApi } from "../api/client";
import type {
  AlgorithmName,
  ImputationMethod,
  MissingDataExperimentResponse,
  SplitStrategy,
} from "../types/api";
import { ErrorBanner, MetricCard } from "../components/StatusViews";

const ALL_LEVELS = [0.05, 0.1, 0.2, 0.3];
const ALL_STRATEGIES: { id: ImputationMethod; label: string }[] = [
  { id: "mean", label: "Mean Imputation" },
  { id: "median", label: "Median Imputation" },
  { id: "drop_rows", label: "Drop Incomplete Rows" },
];

export function MissingDataExperimentPage() {
  const [algorithm, setAlgorithm] = useState<AlgorithmName>("random_forest");
  const [selectedLevels, setSelectedLevels] = useState<number[]>([0.05, 0.1, 0.2, 0.3]);
  const [selectedStrategies, setSelectedStrategies] = useState<ImputationMethod[]>([
    "mean",
    "median",
    "drop_rows",
  ]);
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>("subject_holdout");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<MissingDataExperimentResponse | null>(null);

  const toggleLevel = (lvl: number) => {
    setSelectedLevels((prev) =>
      prev.includes(lvl) ? prev.filter((x) => x !== lvl) : [...prev, lvl].sort()
    );
  };

  const toggleStrategy = (s: ImputationMethod) => {
    setSelectedStrategies((prev) =>
      prev.includes(s) ? prev.filter((x) => x !== s) : [...prev, s]
    );
  };

  const runExperiment = async () => {
    if (selectedLevels.length === 0 || selectedStrategies.length === 0) {
      setError("Select at least one missing percentage and one imputation strategy.");
      return;
    }
    setRunning(true);
    setError(null);
    try {
      const res = await harApi.runMissingDataExperiment({
        algorithm,
        missing_percentages: selectedLevels,
        imputation_strategies: selectedStrategies,
        target: "Locomotion",
        window_size: 60,
        overlap: 0.5,
        split_strategy: splitStrategy,
        test_subject: "S4",
        max_windows_per_session: 200,
        random_seed: 42,
      });
      setResult(res);
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setRunning(false);
    }
  };

  // Transform trials for line chart grouped by missing_pct
  const chartData = result
    ? Array.from(new Set(result.trials.map((t) => t.missing_pct)))
        .sort((a, b) => a - b)
        .map((pct) => {
          const row: Record<string, number | string | null> = {
            missing: `${pct}%`,
            Baseline: Number((result.baseline_f1_macro * 100).toFixed(2)),
          };
          for (const t of result.trials.filter((x) => x.missing_pct === pct)) {
            row[t.imputation_strategy] =
              t.f1_macro !== null ? Number((t.f1_macro * 100).toFixed(2)) : null;
          }
          return row;
        })
    : [];

  return (
    <div className="space-y-6">
      {/* Experiment Setup */}
      <section className="rounded-xl border border-studio-border bg-studio-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-studio-border pb-4">
          <div className="flex items-center gap-2.5">
            <FlaskConical className="h-5 w-5 text-cyan-400" />
            <div>
              <h2 className="text-base font-semibold text-slate-100">
                Missing Sensor Reading Simulation (MCAR)
              </h2>
              <p className="text-xs text-studio-muted">
                Quantify degradation under synthetic 5%–30% sensor dropouts and compare train-fitted
                imputation against listwise row deletion.
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={running}
            onClick={runExperiment}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
          >
            {running ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Running Experiment...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Run Missing-Data Experiment
              </>
            )}
          </button>
        </div>

        <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Classifier Model
            </label>
            <select
              value={algorithm}
              onChange={(e) => setAlgorithm(e.target.value as AlgorithmName)}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
            >
              <option value="random_forest">Random Forest</option>
              <option value="decision_tree">Decision Tree</option>
              <option value="svm">Support Vector Machine (SVM)</option>
              <option value="knn">K-Nearest Neighbors (KNN)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Evaluation Split
            </label>
            <select
              value={splitStrategy}
              onChange={(e) => setSplitStrategy(e.target.value as SplitStrategy)}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
            >
              <option value="subject_holdout">Participant Holdout (Test S4)</option>
              <option value="session_holdout">Session Holdout (ADL4 & ADL5)</option>
            </select>
          </div>

          <div>
            <span className="mb-1.5 block text-xs font-medium text-studio-muted">
              Simulated Missing Levels
            </span>
            <div className="flex flex-wrap gap-2">
              {ALL_LEVELS.map((lvl) => {
                const active = selectedLevels.includes(lvl);
                return (
                  <button
                    key={lvl}
                    type="button"
                    onClick={() => toggleLevel(lvl)}
                    className={`rounded-lg border px-3 py-1.5 font-mono text-xs ${
                      active
                        ? "border-cyan-400 bg-cyan-500/15 text-cyan-300"
                        : "border-studio-border bg-studio-card text-slate-400"
                    }`}
                  >
                    {Math.round(lvl * 100)}%
                  </button>
                );
              })}
            </div>
          </div>

          <div>
            <span className="mb-1.5 block text-xs font-medium text-studio-muted">
              Handling Strategies
            </span>
            <div className="flex flex-wrap gap-1.5">
              {ALL_STRATEGIES.map((st) => {
                const active = selectedStrategies.includes(st.id);
                return (
                  <button
                    key={st.id}
                    type="button"
                    onClick={() => toggleStrategy(st.id)}
                    className={`rounded-lg border px-2.5 py-1.5 text-xs ${
                      active
                        ? "border-blue-400 bg-blue-500/15 text-blue-200"
                        : "border-studio-border bg-studio-card text-slate-400"
                    }`}
                  >
                    {st.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {error && (
          <div className="mt-4">
            <ErrorBanner message={error} onRetry={runExperiment} />
          </div>
        )}
      </section>

      {result && (
        <>
          {/* Baseline Metrics */}
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricCard
              label="Baseline Accuracy"
              value={`${(result.baseline_accuracy * 100).toFixed(2)}%`}
              subtext={`${result.display_name} (no synthetic dropout)`}
              accent="cyan"
            />
            <MetricCard
              label="Baseline Macro F1"
              value={`${(result.baseline_f1_macro * 100).toFixed(2)}%`}
              subtext={`Weighted F1: ${(result.baseline_f1_weighted * 100).toFixed(2)}%`}
              accent="emerald"
            />
            <MetricCard
              label="Natural Missingness"
              value={`${result.natural_missing_pct_in_channels}%`}
              subtext="Naturally present before MCAR injection"
              accent="amber"
            />
            <MetricCard
              label="Reproducible Seed"
              value={result.random_seed}
              subtext={`${result.train_windows} train / ${result.test_windows} test windows`}
              accent="blue"
            />
          </section>

          {/* Chart */}
          <section className="rounded-xl border border-studio-border bg-studio-card p-5">
            <h3 className="text-sm font-semibold text-slate-100">
              Macro F1-Score Degradation Across Simulated Missingness Levels (%)
            </h3>
            <div className="mt-4 h-72">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                  <XAxis dataKey="missing" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={11} domain={[0, 100]} unit="%" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#1e2d4a",
                      color: "#e2e8f0",
                      fontSize: "12px",
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: "12px" }} />
                  <Line
                    type="monotone"
                    dataKey="Baseline"
                    stroke="#64748b"
                    strokeDasharray="5 5"
                    strokeWidth={2}
                  />
                  <Line
                    type="monotone"
                    dataKey="Mean Imputation"
                    stroke="#06b6d4"
                    strokeWidth={2.2}
                  />
                  <Line
                    type="monotone"
                    dataKey="Median Imputation"
                    stroke="#10b981"
                    strokeWidth={2.2}
                  />
                  <Line
                    type="monotone"
                    dataKey="Drop Incomplete Rows"
                    stroke="#f59e0b"
                    strokeWidth={2.2}
                    connectNulls={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* Detailed Trials Table */}
          <section className="rounded-xl border border-studio-border bg-studio-card p-5">
            <h3 className="text-sm font-semibold text-slate-100">
              Experimental Comparison Results
            </h3>
            <div className="studio-table-wrap mt-3 rounded-lg border border-studio-border">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-studio-border text-studio-muted">
                  <tr>
                    <th className="px-3 py-2.5">Missing %</th>
                    <th className="px-3 py-2.5">Strategy</th>
                    <th className="px-3 py-2.5">Accuracy</th>
                    <th className="px-3 py-2.5">Macro F1</th>
                    <th className="px-3 py-2.5">Δ Accuracy</th>
                    <th className="px-3 py-2.5">Δ Macro F1</th>
                    <th className="px-3 py-2.5">Surviving Windows</th>
                    <th className="px-3 py-2.5">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-studio-border/50">
                  {result.trials.map((t, idx) => (
                    <tr key={idx} className="hover:bg-slate-800/40">
                      <td className="px-3 py-2.5 font-mono text-cyan-300 tabular-nums">
                        {t.missing_pct}%
                      </td>
                      <td className="px-3 py-2.5 font-medium text-slate-100">
                        {t.imputation_strategy}
                      </td>
                      <td className="px-3 py-2.5 font-mono tabular-nums">
                        {t.accuracy !== null ? `${(t.accuracy * 100).toFixed(2)}%` : "N/A"}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-emerald-300 tabular-nums">
                        {t.f1_macro !== null ? `${(t.f1_macro * 100).toFixed(2)}%` : "N/A"}
                      </td>
                      <td
                        className={`px-3 py-2.5 font-mono tabular-nums ${
                          t.accuracy_diff === null
                            ? "text-slate-500"
                            : t.accuracy_diff >= 0
                            ? "text-emerald-400"
                            : "text-rose-400"
                        }`}
                      >
                        {t.accuracy_diff !== null
                          ? `${t.accuracy_diff >= 0 ? "+" : ""}${(t.accuracy_diff * 100).toFixed(2)}%`
                          : "—"}
                      </td>
                      <td
                        className={`px-3 py-2.5 font-mono tabular-nums ${
                          t.f1_macro_diff === null
                            ? "text-slate-500"
                            : t.f1_macro_diff >= 0
                            ? "text-emerald-400"
                            : "text-rose-400"
                        }`}
                      >
                        {t.f1_macro_diff !== null
                          ? `${t.f1_macro_diff >= 0 ? "+" : ""}${(t.f1_macro_diff * 100).toFixed(2)}%`
                          : "—"}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-slate-300 tabular-nums">
                        {t.surviving_test_windows} / {t.total_test_windows}
                      </td>
                      <td className="max-w-xs px-3 py-2.5 text-[11px] text-slate-400">
                        {t.note}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Leakage & Limitations */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="rounded-xl border border-studio-border bg-studio-card p-5">
              <h3 className="text-sm font-semibold text-emerald-300">
                Leakage Prevention Guarantees
              </h3>
              <ul className="mt-3 list-disc space-y-2 pl-5 text-xs text-slate-300">
                {result.leakage_prevention_notes.map((n, i) => (
                  <li key={i}>{n}</li>
                ))}
              </ul>
            </div>
            <div className="rounded-xl border border-amber-500/30 bg-amber-950/15 p-5">
              <div className="flex items-center gap-2 text-sm font-semibold text-amber-300">
                <ShieldAlert className="h-4 w-4" />
                Methodological Limitations
              </div>
              <ul className="mt-3 list-disc space-y-2 pl-5 text-xs text-slate-300">
                {result.limitations.map((l, i) => (
                  <li key={i}>{l}</li>
                ))}
              </ul>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
