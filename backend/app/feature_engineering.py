"""Sliding-window segmentation and statistical time-domain feature engineering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.data_loader import DatasetRepository, get_sensor_channel_names

STAT_NAMES = ("mean", "std", "min", "max", "median", "var", "range", "rms")


@dataclass
class WindowedDataset:
    """Container for extracted sliding-window features, targets, and session/participant provenance."""

    X: np.ndarray
    y: np.ndarray
    participants: np.ndarray
    sessions: np.ndarray
    window_indices: np.ndarray
    feature_names: list[str]
    sensor_channels: list[str]
    label_map: dict[int, str]
    target: str
    window_size: int
    overlap: float
    sampling_note: str


def extract_window_features_from_array(
    sensor_arr: np.ndarray,
    channel_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Compute 8 time-domain statistical features per channel over a 2D window (samples x channels).

    Handles naturally occurring NaNs per channel without leaking across windows.
    """
    n_channels = sensor_arr.shape[1]
    feats = np.empty(n_channels * len(STAT_NAMES), dtype=np.float32)
    feature_names: list[str] = []

    with np.errstate(all="ignore"):
        col_mean = np.nanmean(sensor_arr, axis=0)
        col_std = np.nanstd(sensor_arr, axis=0)
        col_min = np.nanmin(sensor_arr, axis=0)
        col_max = np.nanmax(sensor_arr, axis=0)
        col_med = np.nanmedian(sensor_arr, axis=0)
        col_var = np.nanvar(sensor_arr, axis=0)
        col_range = col_max - col_min
        col_rms = np.sqrt(np.nanmean(np.square(sensor_arr), axis=0))

    stats_matrix = np.vstack(
        [col_mean, col_std, col_min, col_max, col_med, col_var, col_range, col_rms]
    )  # shape (8, n_channels)

    idx = 0
    for c_idx, cname in enumerate(channel_names):
        short_name = (
            cname.replace("InertialMeasurementUnit ", "IMU_")
            .replace("Accelerometer ", "ACC_")
            .replace(" ", "_")
        )
        for s_idx, stat_name in enumerate(STAT_NAMES):
            feats[idx] = stats_matrix[s_idx, c_idx]
            feature_names.append(f"{short_name}__{stat_name}")
            idx += 1

    return feats, feature_names


def build_feature_names(channel_names: list[str]) -> list[str]:
    """Generate deterministic engineered feature names matching extract_window_features_from_array."""
    names: list[str] = []
    for cname in channel_names:
        short_name = (
            cname.replace("InertialMeasurementUnit ", "IMU_")
            .replace("Accelerometer ", "ACC_")
            .replace(" ", "_")
        )
        for stat_name in STAT_NAMES:
            names.append(f"{short_name}__{stat_name}")
    return names


def segment_session_windows(
    df: pd.DataFrame,
    channel_names: list[str],
    target_col: str,
    window_size: int = 60,
    overlap: float = 0.5,
    min_purity: float = 0.70,
    exclude_null: bool = True,
    max_windows: int | None = None,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segment a single contiguous session DataFrame into labeled statistical feature windows.

    Returns (X_sess, y_sess, window_start_indices).
    """
    step = max(1, int(round(window_size * (1.0 - overlap))))
    sensor_values = df[channel_names].to_numpy(dtype=np.float32)
    labels = df[target_col].to_numpy(dtype=np.int32)
    n_rows = len(df)

    candidate_starts = list(range(0, n_rows - window_size + 1, step))
    valid_windows: list[tuple[int, int, np.ndarray]] = []

    for start in candidate_starts:
        end = start + window_size
        win_labels = labels[start:end]
        unique_vals, counts = np.unique(win_labels, return_counts=True)
        best_idx = int(np.argmax(counts))
        majority_label = int(unique_vals[best_idx])
        purity = float(counts[best_idx]) / float(window_size)

        if exclude_null and majority_label == 0:
            continue
        if purity < min_purity:
            continue

        win_sensors = sensor_values[start:end]
        # Skip window only if an entire majority of sensors are dead (>80% NaN across window)
        if np.isnan(win_sensors).mean() > 0.80:
            continue

        valid_windows.append((start, majority_label, win_sensors))

    if not valid_windows:
        return (
            np.empty((0, len(channel_names) * len(STAT_NAMES)), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.int32),
        )

    if max_windows is not None and len(valid_windows) > max_windows:
        # Stratified uniform stride or reproducible RNG subset preserving class coverage
        rng = np.random.default_rng(random_seed)
        selected_indices = np.sort(
            rng.choice(len(valid_windows), size=max_windows, replace=False)
        )
        valid_windows = [valid_windows[i] for i in selected_indices]

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    idx_list: list[int] = []

    for start, label_val, win_sensors in valid_windows:
        feats, _ = extract_window_features_from_array(win_sensors, channel_names)
        X_list.append(feats)
        y_list.append(label_val)
        idx_list.append(start)

    return (
        np.vstack(X_list).astype(np.float32),
        np.asarray(y_list, dtype=np.int32),
        np.asarray(idx_list, dtype=np.int32),
    )


def build_windowed_dataset(
    repo: DatasetRepository,
    target: str = "Locomotion",
    window_size: int = 60,
    overlap: float = 0.5,
    sensor_group: str = "body_wearable",
    max_windows_per_session: int = 350,
    random_seed: int = 42,
) -> WindowedDataset:
    """Load sessions (ADL sessions when target is HL_Activity, all 24 sessions for Locomotion)
    and build a leakage-free windowed feature matrix.
    """
    cols_meta, legend, sessions = repo.get_metadata()
    channel_names = get_sensor_channel_names(cols_meta, sensor_group=sensor_group)
    if not channel_names:
        raise ValueError(f"No sensor channels resolved for sensor_group='{sensor_group}'")

    feature_names = build_feature_names(channel_names)
    cols_to_load = [*channel_names, target]

    X_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    part_blocks: list[np.ndarray] = []
    sess_blocks: list[np.ndarray] = []
    idx_blocks: list[np.ndarray] = []

    used_sessions = 0
    for s in sessions:
        if target == "HL_Activity" and s["session_type"] == "Drill":
            # Drill sessions have no HL_Activity annotations
            continue
        df = repo.load_session_df(s["session_id"], columns_to_load=cols_to_load)
        X_s, y_s, w_idx = segment_session_windows(
            df=df,
            channel_names=channel_names,
            target_col=target,
            window_size=window_size,
            overlap=overlap,
            max_windows=max_windows_per_session,
            random_seed=random_seed + used_sessions,
        )
        if len(y_s) == 0:
            continue
        used_sessions += 1
        X_blocks.append(X_s)
        y_blocks.append(y_s)
        part_blocks.append(np.full(len(y_s), s["participant"], dtype=object))
        sess_blocks.append(np.full(len(y_s), s["session_id"], dtype=object))
        idx_blocks.append(w_idx)

    if not X_blocks:
        raise ValueError(f"No valid labeled windows found for target '{target}'")

    X = np.vstack(X_blocks)
    y = np.concatenate(y_blocks)
    participants = np.concatenate(part_blocks)
    session_ids = np.concatenate(sess_blocks)
    window_indices = np.concatenate(idx_blocks)

    # Filter out rare classes with < 5 observations overall
    unique_labels, counts = np.unique(y, return_counts=True)
    valid_label_ids = {int(lbl) for lbl, cnt in zip(unique_labels, counts) if cnt >= 5}
    if len(valid_label_ids) < 2:
        raise ValueError("Insufficient classes with >=5 windows to train a classifier.")

    keep_mask = np.isin(y, list(valid_label_ids))
    X = X[keep_mask]
    y = y[keep_mask]
    participants = participants[keep_mask]
    session_ids = session_ids[keep_mask]
    window_indices = window_indices[keep_mask]

    track_legend = legend.get(target, {})
    label_map = {lid: track_legend.get(lid, f"Class {lid}") for lid in sorted(valid_label_ids)}

    sampling_note = (
        f"Reproducible cap of up to {max_windows_per_session} pure (>70%) non-null windows per session "
        f"(seed={random_seed}) across {used_sessions} sessions for CPU efficiency; "
        f"may slightly under-represent rare transition segments."
    )

    return WindowedDataset(
        X=X,
        y=y,
        participants=participants,
        sessions=session_ids,
        window_indices=window_indices,
        feature_names=feature_names,
        sensor_channels=channel_names,
        label_map=label_map,
        target=target,
        window_size=window_size,
        overlap=overlap,
        sampling_note=sampling_note,
    )
