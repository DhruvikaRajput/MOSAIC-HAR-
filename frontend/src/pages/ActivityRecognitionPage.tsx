import { useState } from "react";
import { CheckCircle2, Cpu, Loader2, Play, Sparkles, XCircle } from "lucide-react";
import { extractApiError, harApi } from "../api/client";
import type {
  AlgorithmName,
  ModelEvaluationResult,
  ModelHyperparameters,
  ModelsResultsResponse,
  PredictResponse,
  SensorGroup,
  SplitStrategy,
} from "../types/api";
import { ErrorBanner, MetricCard } from "../components/StatusViews";

const ALGO_OPTIONS: { id: AlgorithmName; label: string; desc: string }[] = [
  { id: "decision_tree", label: "Decision Tree", desc: "Interpretable CART split rules" },
  { id: "random_forest", label: "Random Forest", desc: "Bagged ensemble of decision trees" },
  { id: "svm", label: "Support Vector Machine", desc: "Margin-maximizing RBF/linear classifier" },
  { id: "knn", label: "K-Nearest Neighbors", desc: "Distance-based instance classifier" },
];

export function ActivityRecognitionPage({
  modelResults,
  onModelTrained,
}: {
  modelResults: ModelsResultsResponse | null;
  onModelTrained: () => Promise<void>;
}) {
  const [algorithm, setAlgorithm] = useState<AlgorithmName>("random_forest");
  const [target, setTarget] = useState<"Locomotion" | "HL_Activity">("Locomotion");
  const [windowSize, setWindowSize] = useState(60);
  const [overlap, setOverlap] = useState(0.5);
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>("subject_holdout");
  const [testSubject, setTestSubject] = useState("S4");
  const [sensorGroup, setSensorGroup] = useState<SensorGroup>("body_wearable");
  const [maxWindowsPerSession, setMaxWindowsPerSession] = useState(300);

  const [hp, setHp] = useState<ModelHyperparameters>({
    dt_max_depth: 10,
    dt_min_samples_leaf: 5,
    rf_n_estimators: 100,
    rf_max_depth: 15,
    svm_kernel: "rbf",
    svm_c: 1.0,
    knn_n_neighbors: 5,
  });

  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<ModelEvaluationResult | null>(null);

  // Prediction state
  const [predAlgo, setPredAlgo] = useState<AlgorithmName>("random_forest");
  const [sampleIdx, setSampleIdx] = useState(0);
  const [customOverrides, setCustomOverrides] = useState<Record<string, string>>({});
  const [useCustomOverrides, setUseCustomOverrides] = useState(false);
  const [predicting, setPredicting] = useState(false);
  const [predError, setPredError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);

  const activeResult =
    lastResult && lastResult.algorithm === algorithm
      ? lastResult
      : modelResults?.results[algorithm] ?? null;

  const predModelResult = modelResults?.results[predAlgo] ?? null;
  const sampleWindows = predModelResult?.sample_test_windows ?? [];

  const handleTrain = async () => {
    setTraining(true);
    setTrainError(null);
    try {
      const res = await harApi.trainModel({
        algorithm,
        target,
        window_size: windowSize,
        overlap,
        split_strategy: splitStrategy,
        test_subject: testSubject,
        sensor_group: sensorGroup,
        max_windows_per_session: maxWindowsPerSession,
        imputation_strategy: "median",
        hyperparameters: hp,
      });
      setLastResult(res);
      setPredAlgo(algorithm);
      setSampleIdx(0);
      setCustomOverrides({});
      await onModelTrained();
    } catch (err) {
      setTrainError(extractApiError(err));
    } finally {
      setTraining(false);
    }
  };

  const handlePredict = async () => {
    setPredicting(true);
    setPredError(null);
    try {
      const parsedOverrides: Record<string, number> = {};
      if (useCustomOverrides) {
        for (const [k, v] of Object.entries(customOverrides)) {
          const num = Number(v);
          if (!Number.isNaN(num) && v.trim() !== "") {
            parsedOverrides[k] = num;
          }
        }
      }
      const res = await harApi.predictActivity({
        algorithm: predAlgo,
        sample_index: sampleIdx,
        features: Object.keys(parsedOverrides).length > 0 ? parsedOverrides : undefined,
      });
      setPrediction(res);
    } catch (err) {
      setPredError(extractApiError(err));
    } finally {
      setPredicting(false);
    }
  };

  const selectedSample = sampleWindows[sampleIdx];

  return (
    <div className="space-y-6">
      {/* Training Workbench */}
      <section className="rounded-xl border border-studio-border bg-studio-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-studio-border pb-4">
          <div>
            <h2 className="text-base font-semibold text-slate-100">
              Model Training Workbench
            </h2>
            <p className="mt-0.5 text-xs text-studio-muted">
              Configure sliding-window segmentation, leakage-free splitting, and classifier hyperparameters.
            </p>
          </div>
          <button
            type="button"
            disabled={training}
            onClick={handleTrain}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-500 px-5 py-2.5 text-sm font-semibold text-slate-950 hover:bg-cyan-400 disabled:opacity-60"
          >
            {training ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Training {ALGO_OPTIONS.find((a) => a.id === algorithm)?.label}...
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                Train Classifier
              </>
            )}
          </button>
        </div>

        {/* Algorithm selector */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {ALGO_OPTIONS.map((opt) => {
            const selected = algorithm === opt.id;
            const isTrained = Boolean(modelResults?.results[opt.id]);
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => setAlgorithm(opt.id)}
                className={`rounded-xl border p-3.5 text-left transition-colors ${
                  selected
                    ? "border-cyan-400 bg-cyan-500/10"
                    : "border-studio-border bg-studio-card hover:border-slate-600"
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-100">{opt.label}</span>
                  {isTrained && (
                    <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300">
                      Trained
                    </span>
                  )}
                </div>
                <p className="mt-1 text-xs text-studio-muted">{opt.desc}</p>
              </button>
            );
          })}
        </div>

        {/* Pipeline & Hyperparameter settings */}
        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Classification Target
            </label>
            <select
              value={target}
              onChange={(e) => setTarget(e.target.value as "Locomotion" | "HL_Activity")}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
            >
              <option value="Locomotion">Locomotion (Stand, Walk, Sit, Lie)</option>
              <option value="HL_Activity">HL_Activity (5 ADL Episodes)</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Splitting Strategy (Zero Leakage)
            </label>
            <select
              value={splitStrategy}
              onChange={(e) => setSplitStrategy(e.target.value as SplitStrategy)}
              className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
            >
              <option value="subject_holdout">Participant Holdout (Leave-One-Subject-Out)</option>
              <option value="session_holdout">Session Holdout (ADL4 & ADL5 Test)</option>
            </select>
          </div>

          {splitStrategy === "subject_holdout" ? (
            <div>
              <label className="mb-1 block text-xs font-medium text-studio-muted">
                Held-out Test Participant
              </label>
              <select
                value={testSubject}
                onChange={(e) => setTestSubject(e.target.value)}
                className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
              >
                {["S1", "S2", "S3", "S4"].map((s) => (
                  <option key={s} value={s}>
                    {s} (Train on other 3)
                  </option>
                ))}
              </select>
            </div>
          ) : (
            <div>
              <label className="mb-1 block text-xs font-medium text-studio-muted">
                Sensor Modality Set
              </label>
              <select
                value={sensorGroup}
                onChange={(e) => setSensorGroup(e.target.value as SensorGroup)}
                className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
              >
                <option value="body_wearable">Core Body Accelerometers (18 ch · 144 feat)</option>
                <option value="extended_wearable">Extended Body + Gyro + Wrists (39 ch · 312 feat)</option>
              </select>
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs font-medium text-studio-muted">
              Window Size (30 Hz) & Overlap
            </label>
            <div className="flex gap-2">
              <select
                value={windowSize}
                onChange={(e) => setWindowSize(Number(e.target.value))}
                className="w-1/2 rounded-lg border border-studio-border bg-studio-card px-2 py-2 text-xs text-slate-100"
              >
                <option value={30}>30 (1.0s)</option>
                <option value={60}>60 (2.0s)</option>
                <option value={90}>90 (3.0s)</option>
                <option value={120}>120 (4.0s)</option>
              </select>
              <select
                value={overlap}
                onChange={(e) => setOverlap(Number(e.target.value))}
                className="w-1/2 rounded-lg border border-studio-border bg-studio-card px-2 py-2 text-xs text-slate-100"
              >
                <option value={0}>0% overlap</option>
                <option value={0.25}>25% overlap</option>
                <option value={0.5}>50% overlap</option>
              </select>
            </div>
          </div>
        </div>

        {/* Algorithm-specific hyperparameters */}
        <div className="mt-4 grid grid-cols-1 gap-4 rounded-lg border border-studio-border bg-studio-card/60 p-4 sm:grid-cols-3">
          {algorithm === "decision_tree" && (
            <>
              <div>
                <label className="mb-1 block text-xs text-studio-muted">
                  Max Depth: <span className="font-mono text-cyan-300">{hp.dt_max_depth}</span>
                </label>
                <input
                  type="range"
                  min={2}
                  max={25}
                  value={hp.dt_max_depth ?? 10}
                  onChange={(e) =>
                    setHp({ ...hp, dt_max_depth: Number(e.target.value) })
                  }
                  className="w-full accent-cyan-400"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-studio-muted">
                  Min Samples per Leaf:{" "}
                  <span className="font-mono text-cyan-300">{hp.dt_min_samples_leaf}</span>
                </label>
                <input
                  type="range"
                  min={1}
                  max={30}
                  value={hp.dt_min_samples_leaf}
                  onChange={(e) =>
                    setHp({ ...hp, dt_min_samples_leaf: Number(e.target.value) })
                  }
                  className="w-full accent-cyan-400"
                />
              </div>
            </>
          )}

          {algorithm === "random_forest" && (
            <>
              <div>
                <label className="mb-1 block text-xs text-studio-muted">
                  Number of Estimators:{" "}
                  <span className="font-mono text-cyan-300">{hp.rf_n_estimators}</span>
                </label>
                <input
                  type="range"
                  min={20}
                  max={250}
                  step={10}
                  value={hp.rf_n_estimators}
                  onChange={(e) =>
                    setHp({ ...hp, rf_n_estimators: Number(e.target.value) })
                  }
                  className="w-full accent-cyan-400"
                />
              </div>
              <div>
                <label className="mb-1 block text-xs text-studio-muted">
                  Max Depth: <span className="font-mono text-cyan-300">{hp.rf_max_depth}</span>
                </label>
                <input
                  type="range"
                  min={4}
                  max={30}
                  value={hp.rf_max_depth ?? 15}
                  onChange={(e) =>
                    setHp({ ...hp, rf_max_depth: Number(e.target.value) })
                  }
                  className="w-full accent-cyan-400"
                />
              </div>
            </>
          )}

          {algorithm === "svm" && (
            <>
              <div>
                <label className="mb-1 block text-xs text-studio-muted">Kernel</label>
                <select
                  value={hp.svm_kernel}
                  onChange={(e) =>
                    setHp({
                      ...hp,
                      svm_kernel: e.target.value as "rbf" | "linear" | "poly",
                    })
                  }
                  className="w-full rounded-lg border border-studio-border bg-studio-surface px-3 py-1.5 text-xs text-slate-100"
                >
                  <option value="rbf">RBF (Gaussian)</option>
                  <option value="linear">Linear</option>
                  <option value="poly">Polynomial</option>
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs text-studio-muted">
                  Regularization C: <span className="font-mono text-cyan-300">{hp.svm_c}</span>
                </label>
                <select
                  value={hp.svm_c}
                  onChange={(e) => setHp({ ...hp, svm_c: Number(e.target.value) })}
                  className="w-full rounded-lg border border-studio-border bg-studio-surface px-3 py-1.5 text-xs text-slate-100"
                >
                  <option value={0.1}>0.1 (stronger margin regularization)</option>
                  <option value={1.0}>1.0 (balanced default)</option>
                  <option value={5.0}>5.0 (tighter fit)</option>
                  <option value={10.0}>10.0</option>
                </select>
              </div>
            </>
          )}

          {algorithm === "knn" && (
            <div>
              <label className="mb-1 block text-xs text-studio-muted">
                Number of Neighbors (k):{" "}
                <span className="font-mono text-cyan-300">{hp.knn_n_neighbors}</span>
              </label>
              <input
                type="range"
                min={1}
                max={25}
                value={hp.knn_n_neighbors}
                onChange={(e) =>
                  setHp({ ...hp, knn_n_neighbors: Number(e.target.value) })
                }
                className="w-full accent-cyan-400"
              />
            </div>
          )}

          <div>
            <label className="mb-1 block text-xs text-studio-muted">
              Max Windows / Session (CPU cap):{" "}
              <span className="font-mono text-cyan-300">{maxWindowsPerSession}</span>
            </label>
            <input
              type="range"
              min={100}
              max={600}
              step={50}
              value={maxWindowsPerSession}
              onChange={(e) => setMaxWindowsPerSession(Number(e.target.value))}
              className="w-full accent-cyan-400"
            />
          </div>
        </div>

        {trainError && (
          <div className="mt-4">
            <ErrorBanner message={trainError} onRetry={handleTrain} />
          </div>
        )}
      </section>

      {/* Active Training Results */}
      {activeResult && (
        <section className="rounded-xl border border-studio-border bg-studio-card p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                {activeResult.display_name} · Latest Evaluation ({activeResult.target})
              </h3>
              <p className="mt-0.5 text-xs text-studio-muted">
                {activeResult.split_description}
              </p>
            </div>
            <span className="rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-mono text-xs text-emerald-300">
              Trained in {activeResult.training_time_sec}s · {activeResult.train_windows.toLocaleString()} train /{" "}
              {activeResult.test_windows.toLocaleString()} test windows
            </span>
          </div>

          <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
            <MetricCard
              label="Accuracy"
              value={`${(activeResult.accuracy * 100).toFixed(2)}%`}
              accent="cyan"
            />
            <MetricCard
              label="Macro F1"
              value={`${(activeResult.f1_macro * 100).toFixed(2)}%`}
              accent="emerald"
            />
            <MetricCard
              label="Weighted F1"
              value={`${(activeResult.f1_weighted * 100).toFixed(2)}%`}
              accent="blue"
            />
            <MetricCard
              label="Precision (W)"
              value={`${(activeResult.precision_weighted * 100).toFixed(2)}%`}
              accent="blue"
            />
            <MetricCard
              label="Recall (W)"
              value={`${(activeResult.recall_weighted * 100).toFixed(2)}%`}
              accent="cyan"
            />
          </div>

          <p className="text-[11px] text-slate-400">{activeResult.sampling_note}</p>
        </section>
      )}

      {/* Activity Prediction Interface */}
      <section className="rounded-xl border border-studio-border bg-studio-surface p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-studio-border pb-4">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-cyan-400" />
            <div>
              <h3 className="text-sm font-semibold text-slate-100">
                Held-Out Window Activity Predictor
              </h3>
              <p className="text-xs text-studio-muted">
                Run real inference using a locally saved classifier pipeline and inspect class probabilities.
              </p>
            </div>
          </div>
          <button
            type="button"
            disabled={predicting || !predModelResult}
            onClick={handlePredict}
            className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500 disabled:opacity-40"
          >
            {predicting ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Predicting...
              </>
            ) : (
              <>
                <Cpu className="h-3.5 w-3.5" />
                Predict Activity
              </>
            )}
          </button>
        </div>

        {!predModelResult ? (
          <p className="mt-4 text-xs text-amber-300">
            Train at least one classifier above to enable real-time inference on held-out test windows.
          </p>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="space-y-4">
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block text-xs font-medium text-studio-muted">
                    Trained Model
                  </label>
                  <select
                    value={predAlgo}
                    onChange={(e) => {
                      setPredAlgo(e.target.value as AlgorithmName);
                      setSampleIdx(0);
                      setCustomOverrides({});
                    }}
                    className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
                  >
                    {Object.values(modelResults?.results ?? {}).map((m) => (
                      <option key={m.algorithm} value={m.algorithm}>
                        {m.display_name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="mb-1 block text-xs font-medium text-studio-muted">
                    Held-out Test Window
                  </label>
                  <select
                    value={sampleIdx}
                    onChange={(e) => {
                      setSampleIdx(Number(e.target.value));
                      setCustomOverrides({});
                    }}
                    className="w-full rounded-lg border border-studio-border bg-studio-card px-3 py-2 text-xs text-slate-100"
                  >
                    {sampleWindows.map((w) => (
                      <option key={w.sample_index} value={w.sample_index}>
                        #{w.sample_index + 1} · {w.session_id} (idx {w.window_index}) — True:{" "}
                        {w.actual_label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              {selectedSample && (
                <div className="rounded-lg border border-studio-border bg-studio-card p-3.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-slate-200">
                      Window Sensor Feature Preview (8 of {predModelResult.num_features} features)
                    </span>
                    <label className="flex items-center gap-1.5 text-[11px] text-cyan-300 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={useCustomOverrides}
                        onChange={(e) => setUseCustomOverrides(e.target.checked)}
                        className="accent-cyan-400"
                      />
                      Edit values manually
                    </label>
                  </div>
                  <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {Object.entries(selectedSample.preview_features).map(([fname, fval]) => (
                      <div key={fname} className="text-[11px]">
                        <span className="block truncate font-mono text-slate-400" title={fname}>
                          {fname}
                        </span>
                        {useCustomOverrides ? (
                          <input
                            type="number"
                            step="any"
                            value={customOverrides[fname] ?? String(fval)}
                            onChange={(e) =>
                              setCustomOverrides({
                                ...customOverrides,
                                [fname]: e.target.value,
                              })
                            }
                            className="mt-0.5 w-full rounded border border-studio-border bg-studio-surface px-2 py-1 font-mono text-slate-100"
                          />
                        ) : (
                          <span className="font-mono text-cyan-300 tabular-nums">{fval}</span>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {predError && <ErrorBanner message={predError} onRetry={handlePredict} />}
            </div>

            {/* Prediction output */}
            <div className="rounded-xl border border-studio-border bg-studio-card p-4">
              {!prediction ? (
                <div className="flex h-full min-h-[200px] items-center justify-center text-center text-xs text-studio-muted">
                  Select a trained model and test window, then click "Predict Activity".
                </div>
              ) : (
                <div className="space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <p className="text-xs uppercase tracking-wider text-studio-muted">
                        Predicted Activity
                      </p>
                      <p className="mt-1 text-2xl font-semibold text-cyan-300">
                        {prediction.predicted_label}
                      </p>
                    </div>
                    {prediction.actual_label && (
                      <div className="text-right">
                        <p className="text-xs uppercase tracking-wider text-studio-muted">
                          Actual Ground Truth
                        </p>
                        <p className="mt-1 inline-flex items-center gap-1.5 text-base font-semibold text-slate-100">
                          {prediction.is_correct ? (
                            <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                          ) : (
                            <XCircle className="h-4 w-4 text-rose-400" />
                          )}
                          {prediction.actual_label}
                        </p>
                      </div>
                    )}
                  </div>

                  {/* Class Probabilities */}
                  {Object.keys(prediction.probabilities).length > 0 && (
                    <div className="space-y-2">
                      <p className="text-xs font-medium text-slate-200">Class Probabilities</p>
                      {Object.entries(prediction.probabilities)
                        .sort((a, b) => b[1] - a[1])
                        .map(([cls, prob]) => (
                          <div key={cls} className="space-y-1">
                            <div className="flex justify-between text-xs">
                              <span className="text-slate-300">{cls}</span>
                              <span className="font-mono text-cyan-300 tabular-nums">
                                {(prob * 100).toFixed(1)}%
                              </span>
                            </div>
                            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-cyan-500"
                                style={{ width: `${Math.max(2, prob * 100)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                    </div>
                  )}

                  <div className="rounded-lg border border-studio-border bg-studio-surface p-3 text-xs leading-relaxed text-slate-300">
                    {prediction.explanation}
                  </div>

                  <div>
                    <p className="mb-1.5 text-xs font-medium text-slate-200">
                      Top Standardized Feature Deviations
                    </p>
                    <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                      {prediction.top_features.map((f) => (
                        <div
                          key={f.feature}
                          className="flex items-center justify-between rounded border border-studio-border/80 bg-studio-surface px-2.5 py-1.5 text-[11px]"
                        >
                          <span className="truncate pr-2 font-mono text-slate-300" title={f.feature}>
                            {f.feature}
                          </span>
                          <span className="shrink-0 font-mono text-cyan-300 tabular-nums">
                            z={f.z_score !== null ? (f.z_score >= 0 ? `+${f.z_score}` : f.z_score) : "—"}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
