import { BookOpen, Cpu, Database, Layers, ShieldAlert } from "lucide-react";

export function AboutProjectPage() {
  return (
    <div className="space-y-6">
      <section className="rounded-xl border border-studio-border bg-studio-surface p-6">
        <div className="flex items-center gap-2 text-cyan-400">
          <BookOpen className="h-5 w-5" />
          <h2 className="text-lg font-semibold text-slate-100">
            OPPORTUNITY++ Activity Recognition Studio
          </h2>
        </div>
        <p className="mt-2 text-sm leading-relaxed text-slate-300">
          A research-oriented full-stack Statistical Machine Learning (SML) platform for
          multimodal Human Activity Recognition (HAR) using wearable inertial sensors and
          ambient environmental sensors from the OPPORTUNITY++ corpus.
        </p>
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-studio-border bg-studio-card p-5 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-cyan-300">
            <Database className="h-4 w-4" />
            Problem Statement & Objectives
          </h3>
          <p className="text-xs leading-relaxed text-slate-300">
            Wearable sensor streams in naturalistic home environments suffer from sensor packet
            dropouts, inter-subject biomechanical variance, class imbalance, and temporal
            autocorrelation. This studio demonstrates a complete end-to-end SML workflow:
            ingesting raw 30 Hz ASCII sensor logs, computing non-leaky sliding-window
            time-domain features, evaluating four classical classifiers under participant-aware
            and session-aware splits, and benchmarking imputation strategies under synthetic
            sensor dropouts.
          </p>
        </div>

        <div className="rounded-xl border border-studio-border bg-studio-card p-5 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-cyan-300">
            <Layers className="h-4 w-4" />
            Dataset & Target Selection
          </h3>
          <p className="text-xs leading-relaxed text-slate-300">
            The OPPORTUNITY++ workspace dataset contains 24 recording sessions across 4
            participants (S1–S4; 5 ADL runs and 1 Drill run per subject), totaling 869,387
            sensor samples across 242 sensor channels and 7 annotation tracks, with 3.97%
            naturally occurring missing values. <strong>Locomotion</strong> (Stand, Walk, Sit,
            Lie) is selected as the primary supervised target due to dense coverage across all
            participants, with <strong>HL_Activity</strong> (5 daily living episodes) available
            as a secondary target.
          </p>
        </div>

        <div className="rounded-xl border border-studio-border bg-studio-card p-5 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-cyan-300">
            <Cpu className="h-4 w-4" />
            Methodology & Classifiers
          </h3>
          <ul className="list-disc space-y-1.5 pl-4 text-xs text-slate-300">
            <li>
              <strong>Feature Engineering:</strong> Contiguous intra-session sliding windows
              (default 2.0s / 60 samples, 50% overlap, ≥70% label purity) summarized via 8
              time-domain statistics per channel (mean, std, min, max, median, variance, range,
              RMS).
            </li>
            <li>
              <strong>Leakage Prevention:</strong> All 7 annotation tracks, timestamps
              (MILLISEC), and participant/session IDs are excluded from predictors. Imputers
              and scalers fit strictly on training windows.
            </li>
            <li>
              <strong>Algorithms:</strong> Decision Tree, Random Forest, Support Vector Machine
              (RBF/Linear/Poly), and K-Nearest Neighbors via Scikit-learn.
            </li>
          </ul>
        </div>

        <div className="rounded-xl border border-studio-border bg-studio-card p-5 space-y-3">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-amber-300">
            <ShieldAlert className="h-4 w-4" />
            Limitations & Future Research
          </h3>
          <ul className="list-disc space-y-1.5 pl-4 text-xs text-slate-300">
            <li>
              Configurable window caps per session keep CPU training responsive on laptops,
              trading off exhaustive transition coverage.
            </li>
            <li>
              MCAR missingness experiments simulate independent dropouts rather than correlated
              burst sensor failures.
            </li>
            <li>
              Future extensions: frequency-domain FFT features, temporal 1D-CNN/LSTM encoders,
              and multimodal fusion with the companion OpenPose skeleton CSVs.
            </li>
          </ul>
        </div>
      </section>
    </div>
  );
}
