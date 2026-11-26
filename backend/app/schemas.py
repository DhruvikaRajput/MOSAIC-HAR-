"""Pydantic schemas for request and response payloads."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    dataset_available: bool
    dataset_message: str
    sessions_detected: int
    trained_models: list[str]


class ColumnMetadata(BaseModel):
    col_index: int
    name: str
    raw_description: str
    category: str
    unit: str
    dtype: str
    is_annotation: bool
    is_leakage_risk: bool
    missing_count: int | None = None
    missing_pct: float | None = None
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    median: float | None = None


class SessionInfo(BaseModel):
    session_id: str
    participant: str
    session_type: str
    rows: int
    sensor_columns: int
    annotation_columns: int
    missing_sensor_cells: int
    missing_sensor_pct: float
    locomotion_labels: list[str]
    hl_activity_labels: list[str]
    file_size_mb: float


class ActivityCount(BaseModel):
    label_id: int
    label_name: str
    count: int
    percentage: float


class DatasetSummaryResponse(BaseModel):
    dataset_name: str
    format_description: str
    sampling_rate_hz: int
    total_files: int
    sensor_files_count: int
    total_size_mb: float
    total_rows: int
    total_columns: int
    sensor_channels_count: int
    annotation_columns_count: int
    participants: list[str]
    sessions: list[SessionInfo]
    total_missing_sensor_cells: int
    overall_missing_pct: float
    primary_target: str
    target_selection_rationale: str
    available_targets: list[str]
    activity_classes_count: int
    leakage_columns: list[str]
    default_sensor_group: str
    default_sensor_channels: list[str]
    missing_by_channel_top: list[ColumnMetadata]
    activity_distribution: dict[str, list[ActivityCount]]


class DatasetPreviewResponse(BaseModel):
    session_id: str
    total_rows_in_session: int
    filtered_rows_count: int
    page: int
    page_size: int
    columns: list[str]
    column_metadata: list[ColumnMetadata]
    rows: list[dict[str, Any]]
    descriptive_stats: list[ColumnMetadata]


class ActivitiesResponse(BaseModel):
    target_track: str
    tracks: dict[str, list[ActivityCount]]
    label_legend: dict[str, dict[int, str]]


class SensorsListResponse(BaseModel):
    total_channels: int
    categories: dict[str, int]
    default_training_channels: list[str]
    channels: list[ColumnMetadata]


class SensorPlotPoint(BaseModel):
    index: int
    millisec: float
    time_sec: float
    value: float | None
    activity_id: int
    activity_name: str


class SignalStats(BaseModel):
    channel: str
    unit: str
    sample_count: int
    valid_count: int
    missing_count: int
    missing_pct: float
    mean: float | None
    std: float | None
    min: float | None
    max: float | None
    median: float | None
    variance: float | None
    value_range: float | None


class SensorPlotResponse(BaseModel):
    session_id: str
    participant: str
    channel: str
    target_track: str
    activity_filter: str | None
    total_matching_samples: int
    downsampled: bool
    points: list[SensorPlotPoint]
    stats: SignalStats


AlgorithmName = Literal["decision_tree", "random_forest", "svm", "knn"]
SplitStrategy = Literal["subject_holdout", "session_holdout"]
SensorGroup = Literal["body_wearable", "extended_wearable"]


class ModelHyperparameters(BaseModel):
    # Decision Tree
    dt_max_depth: int | None = Field(default=10, ge=2, le=40)
    dt_min_samples_leaf: int = Field(default=5, ge=1, le=100)
    # Random Forest
    rf_n_estimators: int = Field(default=100, ge=10, le=400)
    rf_max_depth: int | None = Field(default=15, ge=2, le=40)
    # SVM
    svm_kernel: Literal["rbf", "linear", "poly"] = "rbf"
    svm_c: float = Field(default=1.0, gt=0.01, le=100.0)
    # KNN
    knn_n_neighbors: int = Field(default=5, ge=1, le=50)


class TrainRequest(BaseModel):
    algorithm: AlgorithmName
    target: Literal["Locomotion", "HL_Activity"] = "Locomotion"
    window_size: int = Field(default=60, ge=20, le=300)
    overlap: float = Field(default=0.5, ge=0.0, lt=0.9)
    split_strategy: SplitStrategy = "subject_holdout"
    test_subject: str = "S4"
    sensor_group: SensorGroup = "body_wearable"
    max_windows_per_session: int = Field(default=350, ge=50, le=2000)
    imputation_strategy: Literal["median", "mean"] = "median"
    hyperparameters: ModelHyperparameters = Field(default_factory=ModelHyperparameters)


class ClassReportEntry(BaseModel):
    label: str
    precision: float
    recall: float
    f1_score: float
    support: int


class ModelEvaluationResult(BaseModel):
    algorithm: AlgorithmName
    display_name: str
    target: str
    trained_at: str
    training_time_sec: float
    hyperparameters: dict[str, Any]
    split_strategy: str
    split_description: str
    sensor_group: str
    num_features: int
    num_sensor_channels: int
    window_size: int
    overlap: float
    train_windows: int
    test_windows: int
    sampling_note: str
    labels: list[str]
    accuracy: float
    precision_weighted: float
    recall_weighted: float
    f1_macro: float
    f1_weighted: float
    confusion_matrix: list[list[int]]
    classification_report: list[ClassReportEntry]
    sample_test_windows: list[dict[str, Any]]


class ModelsResultsResponse(BaseModel):
    best_model: str | None
    best_metric: str
    metric_explanations: dict[str, str]
    results: dict[str, ModelEvaluationResult]


class PredictRequest(BaseModel):
    algorithm: AlgorithmName
    sample_index: int | None = Field(default=None, ge=0)
    features: dict[str, float] | None = None


class FeatureContribution(BaseModel):
    feature: str
    value: float
    z_score: float | None = None


class PredictResponse(BaseModel):
    algorithm: str
    display_name: str
    target: str
    predicted_label: str
    actual_label: str | None = None
    is_correct: bool | None = None
    session_id: str | None = None
    window_index: int | None = None
    probabilities: dict[str, float]
    explanation: str
    top_features: list[FeatureContribution]


ImputationMethod = Literal["mean", "median", "drop_rows"]


class MissingDataExperimentRequest(BaseModel):
    algorithm: AlgorithmName = "random_forest"
    missing_percentages: list[float] = Field(default=[0.05, 0.10, 0.20, 0.30])
    imputation_strategies: list[ImputationMethod] = Field(
        default=["mean", "median", "drop_rows"]
    )
    target: Literal["Locomotion", "HL_Activity"] = "Locomotion"
    window_size: int = Field(default=60, ge=20, le=300)
    overlap: float = Field(default=0.5, ge=0.0, lt=0.9)
    split_strategy: SplitStrategy = "subject_holdout"
    test_subject: str = "S4"
    max_windows_per_session: int = Field(default=250, ge=50, le=1000)
    random_seed: int = 42


class MissingDataTrialResult(BaseModel):
    missing_pct: float
    imputation_strategy: str
    algorithm: str
    accuracy: float | None
    f1_macro: float | None
    f1_weighted: float | None
    accuracy_diff: float | None
    f1_macro_diff: float | None
    surviving_test_windows: int
    total_test_windows: int
    dropped_rows_pct: float
    note: str


class MissingDataExperimentResponse(BaseModel):
    algorithm: str
    display_name: str
    target: str
    random_seed: int
    natural_missing_pct_in_channels: float
    baseline_accuracy: float
    baseline_f1_macro: float
    baseline_f1_weighted: float
    train_windows: int
    test_windows: int
    trials: list[MissingDataTrialResult]
    leakage_prevention_notes: list[str]
    limitations: list[str]
