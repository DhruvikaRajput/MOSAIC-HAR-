export interface HealthResponse {
  status: string;
  app_name: string;
  version: string;
  dataset_available: boolean;
  dataset_message: string;
  sessions_detected: number;
  trained_models: string[];
}

export interface ColumnMetadata {
  col_index: number;
  name: string;
  raw_description: string;
  category: string;
  unit: string;
  dtype: string;
  is_annotation: boolean;
  is_leakage_risk: boolean;
  missing_count: number | null;
  missing_pct: number | null;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  median: number | null;
}

export interface SessionInfo {
  session_id: string;
  participant: string;
  session_type: string;
  rows: number;
  sensor_columns: number;
  annotation_columns: number;
  missing_sensor_cells: number;
  missing_sensor_pct: number;
  locomotion_labels: string[];
  hl_activity_labels: string[];
  file_size_mb: number;
}

export interface ActivityCount {
  label_id: number;
  label_name: string;
  count: number;
  percentage: number;
}

export interface DatasetSummaryResponse {
  dataset_name: string;
  format_description: string;
  sampling_rate_hz: number;
  total_files: number;
  sensor_files_count: number;
  total_size_mb: number;
  total_rows: number;
  total_columns: number;
  sensor_channels_count: number;
  annotation_columns_count: number;
  participants: string[];
  sessions: SessionInfo[];
  total_missing_sensor_cells: number;
  overall_missing_pct: number;
  primary_target: string;
  target_selection_rationale: string;
  available_targets: string[];
  activity_classes_count: number;
  leakage_columns: string[];
  default_sensor_group: string;
  default_sensor_channels: string[];
  missing_by_channel_top: ColumnMetadata[];
  activity_distribution: Record<string, ActivityCount[]>;
}

export interface DatasetPreviewResponse {
  session_id: string;
  total_rows_in_session: number;
  filtered_rows_count: number;
  page: number;
  page_size: number;
  columns: string[];
  column_metadata: ColumnMetadata[];
  rows: Array<Record<string, string | number | null>>;
  descriptive_stats: ColumnMetadata[];
}

export interface SensorsListResponse {
  total_channels: number;
  categories: Record<string, number>;
  default_training_channels: string[];
  channels: ColumnMetadata[];
}

export interface SensorPlotPoint {
  index: number;
  millisec: number;
  time_sec: number;
  value: number | null;
  activity_id: number;
  activity_name: string;
}

export interface SignalStats {
  channel: string;
  unit: string;
  sample_count: number;
  valid_count: number;
  missing_count: number;
  missing_pct: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  max: number | null;
  median: number | null;
  variance: number | null;
  value_range: number | null;
}

export interface SensorPlotResponse {
  session_id: string;
  participant: string;
  channel: string;
  target_track: string;
  activity_filter: string | null;
  total_matching_samples: number;
  downsampled: boolean;
  points: SensorPlotPoint[];
  stats: SignalStats;
}

export type AlgorithmName = "decision_tree" | "random_forest" | "svm" | "knn";
export type SplitStrategy = "subject_holdout" | "session_holdout";
export type SensorGroup = "body_wearable" | "extended_wearable";

export interface ModelHyperparameters {
  dt_max_depth: number | null;
  dt_min_samples_leaf: number;
  rf_n_estimators: number;
  rf_max_depth: number | null;
  svm_kernel: "rbf" | "linear" | "poly";
  svm_c: number;
  knn_n_neighbors: number;
}

export interface TrainRequest {
  algorithm: AlgorithmName;
  target: "Locomotion" | "HL_Activity";
  window_size: number;
  overlap: number;
  split_strategy: SplitStrategy;
  test_subject: string;
  sensor_group: SensorGroup;
  max_windows_per_session: number;
  imputation_strategy: "median" | "mean";
  hyperparameters: ModelHyperparameters;
}

export interface ClassReportEntry {
  label: string;
  precision: number;
  recall: number;
  f1_score: number;
  support: number;
}

export interface SampleTestWindow {
  sample_index: number;
  session_id: string;
  window_index: number;
  actual_label: string;
  preview_features: Record<string, number>;
}

export interface ModelEvaluationResult {
  algorithm: AlgorithmName;
  display_name: string;
  target: string;
  trained_at: string;
  training_time_sec: number;
  hyperparameters: Record<string, string | number | boolean | null>;
  split_strategy: string;
  split_description: string;
  sensor_group: string;
  num_features: number;
  num_sensor_channels: number;
  window_size: number;
  overlap: number;
  train_windows: number;
  test_windows: number;
  sampling_note: string;
  labels: string[];
  accuracy: number;
  precision_weighted: number;
  recall_weighted: number;
  f1_macro: number;
  f1_weighted: number;
  confusion_matrix: number[][];
  classification_report: ClassReportEntry[];
  sample_test_windows: SampleTestWindow[];
}

export interface ModelsResultsResponse {
  best_model: string | null;
  best_metric: string;
  metric_explanations: Record<string, string>;
  results: Record<string, ModelEvaluationResult>;
}

export interface FeatureContribution {
  feature: string;
  value: number;
  z_score: number | null;
}

export interface PredictResponse {
  algorithm: string;
  display_name: string;
  target: string;
  predicted_label: string;
  actual_label: string | null;
  is_correct: boolean | null;
  session_id: string | null;
  window_index: number | null;
  probabilities: Record<string, number>;
  explanation: string;
  top_features: FeatureContribution[];
}

export type ImputationMethod = "mean" | "median" | "drop_rows";

export interface MissingDataExperimentRequest {
  algorithm: AlgorithmName;
  missing_percentages: number[];
  imputation_strategies: ImputationMethod[];
  target: "Locomotion" | "HL_Activity";
  window_size: number;
  overlap: number;
  split_strategy: SplitStrategy;
  test_subject: string;
  max_windows_per_session: number;
  random_seed: number;
}

export interface MissingDataTrialResult {
  missing_pct: number;
  imputation_strategy: string;
  algorithm: string;
  accuracy: number | null;
  f1_macro: number | null;
  f1_weighted: number | null;
  accuracy_diff: number | null;
  f1_macro_diff: number | null;
  surviving_test_windows: number;
  total_test_windows: number;
  dropped_rows_pct: number;
  note: string;
}

export interface MissingDataExperimentResponse {
  algorithm: string;
  display_name: string;
  target: string;
  random_seed: number;
  natural_missing_pct_in_channels: number;
  baseline_accuracy: number;
  baseline_f1_macro: number;
  baseline_f1_weighted: number;
  train_windows: number;
  test_windows: number;
  trials: MissingDataTrialResult[];
  leakage_prevention_notes: string[];
  limitations: string[];
}
