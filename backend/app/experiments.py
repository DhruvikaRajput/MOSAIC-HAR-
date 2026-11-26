"""Missing-data simulation experiment (MCAR sensor dropout + imputation vs deletion)."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from app.config import settings
from app.data_loader import DatasetRepository, dataset_repo, get_sensor_channel_names
from app.evaluation import evaluate_predictions
from app.feature_engineering import STAT_NAMES, build_feature_names
from app.model_trainer import ALGORITHM_DISPLAY_NAMES
from app.schemas import MissingDataExperimentRequest


def _extract_features_batch(raw_windows: np.ndarray) -> np.ndarray:
    """Vectorized extraction of 8 statistical features across (n_windows, window_size, n_channels)."""
    n_win, _, n_ch = raw_windows.shape
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", category=RuntimeWarning)
        f_mean = np.nanmean(raw_windows, axis=1)
        f_std = np.nanstd(raw_windows, axis=1)
        f_min = np.nanmin(raw_windows, axis=1)
        f_max = np.nanmax(raw_windows, axis=1)
        f_med = np.nanmedian(raw_windows, axis=1)
        f_var = np.nanvar(raw_windows, axis=1)
        f_range = f_max - f_min
        f_rms = np.sqrt(np.nanmean(np.square(raw_windows), axis=1))

    # Stack to (n_win, n_ch, 8) then reshape to (n_win, n_ch * 8) matching extract_window_features_from_array
    stacked = np.stack(
        [f_mean, f_std, f_min, f_max, f_med, f_var, f_range, f_rms],
        axis=2,
    )
    return stacked.reshape(n_win, n_ch * len(STAT_NAMES)).astype(np.float32)


def _slice_raw_windows(
    repo: DatasetRepository,
    channel_names: list[str],
    target: str,
    window_size: int,
    overlap: float,
    max_windows_per_session: int,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[int, str], float]:
    """Slice contiguous sessions into raw 3D sensor windows (N, W, C) before feature extraction."""
    _, legend, sessions = repo.get_metadata()
    step = max(1, int(round(window_size * (1.0 - overlap))))
    cols_to_load = [*channel_names, target]

    raw_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    part_blocks: list[np.ndarray] = []
    sess_blocks: list[np.ndarray] = []
    total_cells = 0
    natural_nans = 0

    for idx_s, s in enumerate(sessions):
        if target == "HL_Activity" and s["session_type"] == "Drill":
            continue
        df = repo.load_session_df(s["session_id"], columns_to_load=cols_to_load)
        sensor_vals = df[channel_names].to_numpy(dtype=np.float32)
        labels = df[target].to_numpy(dtype=np.int32)
        total_cells += sensor_vals.size
        natural_nans += int(np.isnan(sensor_vals).sum())

        n_rows = len(df)
        candidates: list[tuple[int, int]] = []
        for start in range(0, n_rows - window_size + 1, step):
            win_lbls = labels[start : start + window_size]
            u, c = np.unique(win_lbls, return_counts=True)
            best = int(np.argmax(c))
            maj = int(u[best])
            if maj == 0 or (c[best] / window_size) < 0.70:
                continue
            win_s = sensor_vals[start : start + window_size]
            if np.isnan(win_s).mean() > 0.80:
                continue
            candidates.append((start, maj))

        if not candidates:
            continue
        if len(candidates) > max_windows_per_session:
            rng = np.random.default_rng(random_seed + idx_s)
            chosen = np.sort(rng.choice(len(candidates), size=max_windows_per_session, replace=False))
            candidates = [candidates[i] for i in chosen]

        sess_raw = np.stack([sensor_vals[st : st + window_size] for st, _ in candidates], axis=0)
        sess_y = np.asarray([lbl for _, lbl in candidates], dtype=np.int32)
        raw_blocks.append(sess_raw)
        y_blocks.append(sess_y)
        part_blocks.append(np.full(len(sess_y), s["participant"], dtype=object))
        sess_blocks.append(np.full(len(sess_y), s["session_id"], dtype=object))

    raw_all = np.concatenate(raw_blocks, axis=0)
    y_all = np.concatenate(y_blocks)
    parts_all = np.concatenate(part_blocks)
    sess_all = np.concatenate(sess_blocks)

    u_lbls, u_cnts = np.unique(y_all, return_counts=True)
    valid_ids = {int(l) for l, c in zip(u_lbls, u_cnts) if c >= 5}
    mask = np.isin(y_all, list(valid_ids))
    track_legend = legend.get(target, {})
    label_map = {lid: track_legend.get(lid, f"Class {lid}") for lid in sorted(valid_ids)}
    nat_pct = round(100.0 * natural_nans / max(1, total_cells), 2)

    return raw_all[mask], y_all[mask], parts_all[mask], sess_all[mask], label_map, nat_pct


def _make_classifier(algorithm: str, seed: int) -> Any:
    if algorithm == "decision_tree":
        return DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=seed)
    if algorithm == "random_forest":
        return RandomForestClassifier(n_estimators=100, max_depth=15, random_state=seed, n_jobs=1)
    if algorithm == "svm":
        return SVC(kernel="rbf", C=1.0, probability=False, random_state=seed)
    if algorithm == "knn":
        return KNeighborsClassifier(n_neighbors=5, n_jobs=1)
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def run_missing_data_experiment(
    req: MissingDataExperimentRequest,
    repo: DatasetRepository | None = None,
) -> dict[str, Any]:
    """Run controlled MCAR missing-data simulation comparing mean/median imputation and row deletion."""
    active_repo = repo or dataset_repo
    cols_meta, _, _ = active_repo.get_metadata()
    channel_names = get_sensor_channel_names(cols_meta, sensor_group="body_wearable")

    raw_all, y_all, parts_all, sess_all, label_map, nat_missing_pct = _slice_raw_windows(
        repo=active_repo,
        channel_names=channel_names,
        target=req.target,
        window_size=req.window_size,
        overlap=req.overlap,
        max_windows_per_session=req.max_windows_per_session,
        random_seed=req.random_seed,
    )

    if req.split_strategy == "subject_holdout":
        avail = sorted(set(parts_all.tolist()))
        subj = req.test_subject if req.test_subject in avail else avail[-1]
        test_mask = parts_all == subj
    else:
        test_mask = np.array([("ADL4" in sid or "ADL5" in sid) for sid in sess_all], dtype=bool)
    train_mask = ~test_mask

    raw_train, y_train = raw_all[train_mask], y_all[train_mask]
    raw_test, y_test = raw_all[test_mask], y_all[test_mask]

    if req.algorithm == "svm" and len(raw_train) > settings.max_svm_train_samples:
        rng_sub = np.random.default_rng(req.random_seed)
        idx = np.sort(rng_sub.choice(len(raw_train), size=settings.max_svm_train_samples, replace=False))
        raw_train = raw_train[idx]
        y_train = y_train[idx]

    # Fit channel-level statistics STRICTLY on training data (zero test leakage)
    with np.errstate(all="ignore"):
        train_channel_means = np.nanmean(raw_train, axis=(0, 1))
        train_channel_medians = np.nanmedian(raw_train, axis=(0, 1))
    train_channel_means = np.where(np.isnan(train_channel_means), 0.0, train_channel_means)
    train_channel_medians = np.where(np.isnan(train_channel_medians), 0.0, train_channel_medians)

    # Baseline on original uncorrupted data (with natural missingness imputed from train only)
    X_train_base = _extract_features_batch(raw_train)
    X_test_base = _extract_features_batch(raw_test)

    baseline_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", _make_classifier(req.algorithm, req.random_seed)),
        ]
    )
    baseline_pipe.fit(X_train_base, y_train)
    y_pred_base = baseline_pipe.predict(X_test_base)
    base_metrics = evaluate_predictions(y_test, y_pred_base, label_map)
    base_acc = base_metrics["accuracy"]
    base_f1 = base_metrics["f1_macro"]
    base_f1_w = base_metrics["f1_weighted"]

    trials: list[dict[str, Any]] = []
    for rate in sorted(set(req.missing_percentages)):
        if rate <= 0.0 or rate >= 1.0:
            continue
        rng = np.random.default_rng(req.random_seed + int(round(rate * 1000)))
        drop_mask = rng.random(size=raw_test.shape) < rate
        corrupted_test = raw_test.copy()
        corrupted_test[drop_mask] = np.nan

        for strategy in req.imputation_strategies:
            if strategy == "mean":
                filled = np.where(np.isnan(corrupted_test), train_channel_means[None, None, :], corrupted_test)
                X_test_imp = _extract_features_batch(filled)
                y_pred = baseline_pipe.predict(X_test_imp)
                m = evaluate_predictions(y_test, y_pred, label_map)
                trials.append(
                    {
                        "missing_pct": round(rate * 100.0, 1),
                        "imputation_strategy": "Mean Imputation",
                        "algorithm": req.algorithm,
                        "accuracy": m["accuracy"],
                        "f1_macro": m["f1_macro"],
                        "f1_weighted": m["f1_weighted"],
                        "accuracy_diff": round(m["accuracy"] - base_acc, 4),
                        "f1_macro_diff": round(m["f1_macro"] - base_f1, 4),
                        "surviving_test_windows": int(len(y_test)),
                        "total_test_windows": int(len(y_test)),
                        "dropped_rows_pct": 0.0,
                        "note": "Channel means fitted strictly on training windows imputed missing raw sensor values.",
                    }
                )
            elif strategy == "median":
                filled = np.where(np.isnan(corrupted_test), train_channel_medians[None, None, :], corrupted_test)
                X_test_imp = _extract_features_batch(filled)
                y_pred = baseline_pipe.predict(X_test_imp)
                m = evaluate_predictions(y_test, y_pred, label_map)
                trials.append(
                    {
                        "missing_pct": round(rate * 100.0, 1),
                        "imputation_strategy": "Median Imputation",
                        "algorithm": req.algorithm,
                        "accuracy": m["accuracy"],
                        "f1_macro": m["f1_macro"],
                        "f1_weighted": m["f1_weighted"],
                        "accuracy_diff": round(m["accuracy"] - base_acc, 4),
                        "f1_macro_diff": round(m["f1_macro"] - base_f1, 4),
                        "surviving_test_windows": int(len(y_test)),
                        "total_test_windows": int(len(y_test)),
                        "dropped_rows_pct": 0.0,
                        "note": "Channel medians fitted strictly on training windows imputed missing raw sensor values.",
                    }
                )
            elif strategy == "drop_rows":
                # Listwise deletion at raw timestep level: keep only timesteps with zero NaNs across channels
                complete_timestep_mask = ~np.isnan(corrupted_test).any(axis=2)  # (n_win, W)
                complete_counts = complete_timestep_mask.sum(axis=1)
                surviving_win_mask = complete_counts >= 2
                surviving_count = int(surviving_win_mask.sum())
                total_timesteps = corrupted_test.shape[0] * corrupted_test.shape[1]
                dropped_ts_pct = round(
                    100.0 * (1.0 - float(complete_timestep_mask.sum()) / max(1, total_timesteps)),
                    2,
                )

                if surviving_count < 5:
                    trials.append(
                        {
                            "missing_pct": round(rate * 100.0, 1),
                            "imputation_strategy": "Drop Incomplete Rows",
                            "algorithm": req.algorithm,
                            "accuracy": None,
                            "f1_macro": None,
                            "f1_weighted": None,
                            "accuracy_diff": None,
                            "f1_macro_diff": None,
                            "surviving_test_windows": surviving_count,
                            "total_test_windows": int(len(y_test)),
                            "dropped_rows_pct": dropped_ts_pct,
                            "note": (
                                f"Listwise deletion removed {dropped_ts_pct}% of timesteps across {len(channel_names)} channels, "
                                f"leaving only {surviving_count} test windows with >=2 complete samples."
                            ),
                        }
                    )
                else:
                    # Extract features from only the complete timesteps in each surviving window
                    surv_feats = []
                    for w_idx in np.where(surviving_win_mask)[0]:
                        clean_rows = corrupted_test[w_idx][complete_timestep_mask[w_idx]]
                        # Compute 8 stats over surviving timesteps
                        f_mean = np.mean(clean_rows, axis=0)
                        f_std = np.std(clean_rows, axis=0)
                        f_min = np.min(clean_rows, axis=0)
                        f_max = np.max(clean_rows, axis=0)
                        f_med = np.median(clean_rows, axis=0)
                        f_var = np.var(clean_rows, axis=0)
                        f_range = f_max - f_min
                        f_rms = np.sqrt(np.mean(np.square(clean_rows), axis=0))
                        stacked = np.stack([f_mean, f_std, f_min, f_max, f_med, f_var, f_range, f_rms], axis=1)
                        surv_feats.append(stacked.reshape(-1))
                    X_surv = np.asarray(surv_feats, dtype=np.float32)
                    y_surv = y_test[surviving_win_mask]
                    y_pred = baseline_pipe.predict(X_surv)
                    m = evaluate_predictions(y_surv, y_pred, label_map)
                    trials.append(
                        {
                            "missing_pct": round(rate * 100.0, 1),
                            "imputation_strategy": "Drop Incomplete Rows",
                            "algorithm": req.algorithm,
                            "accuracy": m["accuracy"],
                            "f1_macro": m["f1_macro"],
                            "f1_weighted": m["f1_weighted"],
                            "accuracy_diff": round(m["accuracy"] - base_acc, 4),
                            "f1_macro_diff": round(m["f1_macro"] - base_f1, 4),
                            "surviving_test_windows": surviving_count,
                            "total_test_windows": int(len(y_test)),
                            "dropped_rows_pct": dropped_ts_pct,
                            "note": (
                                f"Evaluated on {surviving_count}/{len(y_test)} surviving windows "
                                f"({dropped_ts_pct}% incomplete raw timesteps dropped)."
                            ),
                        }
                    )

    return {
        "algorithm": req.algorithm,
        "display_name": ALGORITHM_DISPLAY_NAMES[req.algorithm],
        "target": req.target,
        "random_seed": req.random_seed,
        "natural_missing_pct_in_channels": nat_missing_pct,
        "baseline_accuracy": base_acc,
        "baseline_f1_macro": base_f1,
        "baseline_f1_weighted": base_f1_w,
        "train_windows": int(len(y_train)),
        "test_windows": int(len(y_test)),
        "trials": trials,
        "leakage_prevention_notes": [
            "Train and test sessions are split by subject/session BEFORE any missingness or imputation.",
            "Mean and median channel statistics are computed strictly from training windows and applied to corrupted test windows.",
            "StandardScaler and classifier weights are fitted exclusively on uncorrupted training data.",
        ],
        "limitations": [
            f"Naturally occurring missing values (~{nat_missing_pct}% in selected wearable channels; 3.97% across all 243 dataset columns) are already present in the baseline before synthetic MCAR dropout.",
            "Simulated missingness assumes Missing Completely At Random (MCAR) independent dropouts per sample/channel, whereas real Bluetooth/wearable sensor outages often occur in contiguous burst dropouts (MNAR/MAR).",
            "Under high multivariate missingness (20%-30% across 18 channels), listwise row deletion drops almost all timesteps because the probability of all 18 channels being simultaneously present is (1-p)^18.",
        ],
    }
