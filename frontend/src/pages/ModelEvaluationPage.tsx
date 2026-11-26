import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Award } from "lucide-react";
import type { AlgorithmName, ModelsResultsResponse } from "../types/api";
import type { PageId } from "../components/Layout";
import { EmptyState } from "../components/StatusViews";

export function ModelEvaluationPage({
  modelResults,
  onNavigate,
}: {
  modelResults: ModelsResultsResponse | null;
  onNavigate: (page: PageId) => void;
}) {
  const entries = modelResults ? Object.values(modelResults.results) : [];
  const [selectedAlgo, setSelectedAlgo] = useState<AlgorithmName | "">("");

  if (entries.length === 0) {
    return (
      <EmptyState
        title="No evaluated models available"
        description="Train one or more classifiers on the Activity Recognition page to inspect comparison charts, confusion matrices, and per-class precision/recall/F1 reports."
        action={
          <button
            type="button"
            onClick={() => onNavigate("recognition")}
            className="rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 hover:bg-cyan-400"
          >
            Train Classifiers
          </button>
        }
      />
    );
  }

  const activeModel =
    entries.find((m) => m.algorithm === selectedAlgo) ?? entries[0];

  const chartData = entries.map((m) => ({
    name: m.display_name.replace("Support Vector Machine (SVM)", "SVM").replace("K-Nearest Neighbors (KNN)", "KNN"),
    Accuracy: Number((m.accuracy * 100).toFixed(2)),
    "Macro F1": Number((m.f1_macro * 100).toFixed(2)),
    "Weighted F1": Number((m.f1_weighted * 100).toFixed(2)),
  }));

  const maxCmVal = Math.max(
    1,
    ...activeModel.confusion_matrix.flatMap((row) => row)
  );

  return (
    <div className="space-y-6">
      {/* Best model highlight */}
      {modelResults?.best_model && (
        <section className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4">
          <div className="flex items-center gap-3">
            <Award className="h-6 w-6 text-emerald-400" />
            <div>
              <p className="text-sm font-semibold text-emerald-200">
                Top Performing Classifier: {modelResults.best_model}
              </p>
              <p className="text-xs text-emerald-300/80">
                Ranked by Macro F1-score (unweighted average across all activity classes).
              </p>
            </div>
          </div>
          <span className="rounded-lg border border-emerald-500/30 bg-emerald-900/30 px-3 py-1 font-mono text-xs text-emerald-200">
            {entries.length} / 4 models evaluated
          </span>
        </section>
      )}

      {/* Model Comparison Chart */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-studio-border bg-studio-card p-5 lg:col-span-2">
          <h3 className="text-sm font-semibold text-slate-100">
            Classifier Comparison (% on Held-Out Test Split)
          </h3>
          <div className="mt-4 h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 16, left: 0, bottom: 8 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e2d4a" />
                <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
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
                <Bar dataKey="Accuracy" fill="#06b6d4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Macro F1" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Weighted F1" fill="#3b82f6" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Metric Explanations */}
        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Understanding Evaluation Metrics
          </h3>
          <dl className="mt-3 space-y-3 text-xs">
            {Object.entries(modelResults?.metric_explanations ?? {}).map(([k, desc]) => (
              <div key={k} className="rounded-lg border border-studio-border/80 bg-studio-surface p-2.5">
                <dt className="font-mono font-semibold text-cyan-300">{k}</dt>
                <dd className="mt-1 leading-relaxed text-slate-300">{desc}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      {/* Comparison Table */}
      <section className="rounded-xl border border-studio-border bg-studio-card p-5">
        <h3 className="text-sm font-semibold text-slate-100">All Trained Classifiers</h3>
        <div className="studio-table-wrap mt-3 rounded-lg border border-studio-border">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-studio-border text-studio-muted">
              <tr>
                <th className="px-4 py-3">Model</th>
                <th className="px-4 py-3">Accuracy</th>
                <th className="px-4 py-3">Precision (W)</th>
                <th className="px-4 py-3">Recall (W)</th>
                <th className="px-4 py-3">Macro F1</th>
                <th className="px-4 py-3">Weighted F1</th>
                <th className="px-4 py-3">Train / Test</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-studio-border/50">
              {entries.map((m) => (
                <tr
                  key={m.algorithm}
                  onClick={() => setSelectedAlgo(m.algorithm)}
                  className={`cursor-pointer transition-colors ${
                    activeModel.algorithm === m.algorithm
                      ? "bg-cyan-500/10"
                      : "hover:bg-slate-800/40"
                  }`}
                >
                  <td className="px-4 py-3 font-medium text-slate-100">{m.display_name}</td>
                  <td className="px-4 py-3 font-mono text-cyan-300 tabular-nums">
                    {(m.accuracy * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono tabular-nums">
                    {(m.precision_weighted * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono tabular-nums">
                    {(m.recall_weighted * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono text-emerald-300 tabular-nums">
                    {(m.f1_macro * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono text-blue-300 tabular-nums">
                    {(m.f1_weighted * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono text-slate-400 tabular-nums">
                    {m.train_windows} / {m.test_windows}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Confusion Matrix & Classification Report for selected model */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Confusion Matrix — {activeModel.display_name}
              </h3>
              <p className="text-xs text-studio-muted">
                Rows = True Activity, Columns = Predicted Activity
              </p>
            </div>
            <select
              value={activeModel.algorithm}
              onChange={(e) => setSelectedAlgo(e.target.value as AlgorithmName)}
              className="rounded-lg border border-studio-border bg-studio-surface px-2.5 py-1.5 text-xs text-slate-100"
            >
              {entries.map((m) => (
                <option key={m.algorithm} value={m.algorithm}>
                  {m.display_name}
                </option>
              ))}
            </select>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-collapse text-center text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-[11px] text-studio-muted">True \ Pred</th>
                  {activeModel.labels.map((lbl) => (
                    <th key={lbl} className="p-2 font-medium text-cyan-300">
                      {lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {activeModel.confusion_matrix.map((row, rIdx) => (
                  <tr key={activeModel.labels[rIdx]}>
                    <th className="p-2 text-left font-medium text-slate-200">
                      {activeModel.labels[rIdx]}
                    </th>
                    {row.map((cell, cIdx) => {
                      const intensity = cell / maxCmVal;
                      const isDiag = rIdx === cIdx;
                      const bg = isDiag
                        ? `rgba(6, 182, 212, ${0.15 + intensity * 0.65})`
                        : `rgba(244, 63, 94, ${cell > 0 ? 0.1 + intensity * 0.45 : 0.04})`;
                      return (
                        <td
                          key={cIdx}
                          style={{ backgroundColor: bg }}
                          className="border border-studio-border/80 p-2.5 font-mono font-semibold text-slate-100 tabular-nums"
                        >
                          {cell}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-studio-border bg-studio-card p-5">
          <h3 className="text-sm font-semibold text-slate-100">
            Per-Class Classification Report — {activeModel.display_name}
          </h3>
          <div className="studio-table-wrap mt-4 rounded-lg border border-studio-border">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-studio-border text-studio-muted">
                <tr>
                  <th className="px-3 py-2.5">Activity Class</th>
                  <th className="px-3 py-2.5">Precision</th>
                  <th className="px-3 py-2.5">Recall</th>
                  <th className="px-3 py-2.5">F1-Score</th>
                  <th className="px-3 py-2.5">Support</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-studio-border/50">
                {activeModel.classification_report.map((row) => (
                  <tr key={row.label} className="hover:bg-slate-800/40">
                    <td className="px-3 py-2.5 font-medium text-slate-100">{row.label}</td>
                    <td className="px-3 py-2.5 font-mono text-cyan-300 tabular-nums">
                      {(row.precision * 100).toFixed(2)}%
                    </td>
                    <td className="px-3 py-2.5 font-mono text-blue-300 tabular-nums">
                      {(row.recall * 100).toFixed(2)}%
                    </td>
                    <td className="px-3 py-2.5 font-mono text-emerald-300 tabular-nums">
                      {(row.f1_score * 100).toFixed(2)}%
                    </td>
                    <td className="px-3 py-2.5 font-mono text-slate-400 tabular-nums">
                      {row.support}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
}
