"""Model training service, caching, and local artifact persistence."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from app.config import settings
from app.data_loader import DatasetRepository, dataset_repo
from app.evaluation import METRIC_EXPLANATIONS, evaluate_predictions
from app.feature_engineering import WindowedDataset, build_windowed_dataset
from app.preprocessing import build_preprocessor, split_windowed_dataset
from app.schemas import AlgorithmName, TrainRequest

ALGORITHM_DISPLAY_NAMES: dict[AlgorithmName, str] = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "Support Vector Machine (SVM)",
    "knn": "K-Nearest Neighbors (KNN)",
}


class ModelService:
    """Trains, caches, persists, and retrieves scikit-learn HAR models."""

    def __init__(self, repo: DatasetRepository | None = None, models_dir: Path | None = None) -> None:
        self.repo = repo or dataset_repo
        self.models_dir = models_dir or settings.saved_models_dir
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._window_cache: dict[tuple[Any, ...], WindowedDataset] = {}

    def _registry_path(self) -> Path:
        return self.models_dir / "results_registry.json"

    def _model_path(self, algorithm: AlgorithmName) -> Path:
        return self.models_dir / f"model_{algorithm}.joblib"

    def load_registry(self) -> dict[str, Any]:
        reg_path = self._registry_path()
        if not reg_path.is_file():
            return {}
        try:
            return json.loads(reg_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_registry(self, registry: dict[str, Any]) -> None:
        self._registry_path().write_text(json.dumps(registry, indent=2), encoding="utf-8")

    def list_trained_models(self) -> list[str]:
        reg = self.load_registry()
        return [
            algo
            for algo in reg
            if self._model_path(algo).is_file()  # type: ignore[arg-type]
        ]

    def get_windowed_dataset(
        self,
        target: str,
        window_size: int,
        overlap: float,
        sensor_group: str,
        max_windows_per_session: int,
    ) -> WindowedDataset:
        key = (
            str(self.repo.dataset_dir),
            target,
            window_size,
            round(overlap, 3),
            sensor_group,
            max_windows_per_session,
        )
        if key not in self._window_cache:
            self._window_cache[key] = build_windowed_dataset(
                repo=self.repo,
                target=target,
                window_size=window_size,
                overlap=overlap,
                sensor_group=sensor_group,
                max_windows_per_session=max_windows_per_session,
                random_seed=settings.random_seed,
            )
        return self._window_cache[key]

    def _build_estimator(self, req: TrainRequest) -> tuple[Any, dict[str, Any]]:
        hp = req.hyperparameters
        seed = settings.random_seed
        if req.algorithm == "decision_tree":
            est = DecisionTreeClassifier(
                max_depth=hp.dt_max_depth,
                min_samples_leaf=hp.dt_min_samples_leaf,
                random_state=seed,
            )
            used_hp = {
                "max_depth": hp.dt_max_depth,
                "min_samples_leaf": hp.dt_min_samples_leaf,
                "random_state": seed,
            }
        elif req.algorithm == "random_forest":
            est = RandomForestClassifier(
                n_estimators=hp.rf_n_estimators,
                max_depth=hp.rf_max_depth,
                random_state=seed,
                n_jobs=1,
            )
            used_hp = {
                "n_estimators": hp.rf_n_estimators,
                "max_depth": hp.rf_max_depth,
                "random_state": seed,
            }
        elif req.algorithm == "svm":
            est = SVC(
                kernel=hp.svm_kernel,
                C=hp.svm_c,
                probability=True,
                random_state=seed,
            )
            used_hp = {
                "kernel": hp.svm_kernel,
                "C": hp.svm_c,
                "probability": True,
                "random_state": seed,
            }
        elif req.algorithm == "knn":
            est = KNeighborsClassifier(
                n_neighbors=hp.knn_n_neighbors,
                n_jobs=1,
            )
            used_hp = {
                "n_neighbors": hp.knn_n_neighbors,
            }
        else:
            raise ValueError(f"Unsupported algorithm: {req.algorithm}")
        return est, used_hp

    def train_model(self, req: TrainRequest) -> dict[str, Any]:
        """Execute full leakage-free ML training, evaluation, and artifact persistence."""
        t0 = time.perf_counter()

        dataset = self.get_windowed_dataset(
            target=req.target,
            window_size=req.window_size,
            overlap=req.overlap,
            sensor_group=req.sensor_group,
            max_windows_per_session=req.max_windows_per_session,
        )
        split = split_windowed_dataset(
            dataset=dataset,
            split_strategy=req.split_strategy,
            test_subject=req.test_subject,
        )

        X_train = split.X_train
        y_train = split.y_train
        sampling_note = dataset.sampling_note

        # Reproducible SVM subset cap for CPU responsiveness
        if req.algorithm == "svm" and len(X_train) > settings.max_svm_train_samples:
            rng = np.random.default_rng(settings.random_seed)
            subset_idx = np.sort(
                rng.choice(len(X_train), size=settings.max_svm_train_samples, replace=False)
            )
            X_train = X_train[subset_idx]
            y_train = y_train[subset_idx]
            sampling_note += (
                f" SVM trained on a reproducible stratified-free subset of "
                f"{settings.max_svm_train_samples} training windows (seed={settings.random_seed}) for CPU efficiency."
            )

        needs_scaling = req.algorithm in ("svm", "knn")
        preprocessor = build_preprocessor(
            imputation_strategy=req.imputation_strategy,
            scale=True if needs_scaling else True,
        )
        estimator, used_hp = self._build_estimator(req)
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("classifier", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(split.X_test)
        metrics = evaluate_predictions(split.y_test, y_pred, dataset.label_map)
        elapsed = round(time.perf_counter() - t0, 3)

        # Compute training feature means/stds from preprocessor for prediction explanations
        scaler = pipeline.named_steps["preprocessor"].named_steps.get("scaler")
        train_means = scaler.mean_.tolist() if scaler is not None else np.nanmean(X_train, axis=0).tolist()
        train_stds = scaler.scale_.tolist() if scaler is not None else np.nanstd(X_train, axis=0).tolist()

        # Store up to 25 real held-out test windows so user can inspect & predict with real ground truth
        sample_count = min(25, len(split.X_test))
        step = max(1, len(split.X_test) // max(1, sample_count))
        sample_indices = list(range(0, len(split.X_test), step))[:sample_count]

        sample_test_windows: list[dict[str, Any]] = []
        for pos in sample_indices:
            row_vals = split.X_test[pos]
            feat_dict = {
                fname: (0.0 if np.isnan(val) else round(float(val), 4))
                for fname, val in zip(dataset.feature_names, row_vals)
            }
            actual_id = int(split.y_test[pos])
            sample_test_windows.append(
                {
                    "sample_index": len(sample_test_windows),
                    "session_id": str(split.test_sessions[pos]),
                    "window_index": int(split.test_window_indices[pos]),
                    "actual_label_id": actual_id,
                    "actual_label": dataset.label_map.get(actual_id, str(actual_id)),
                    "features": feat_dict,
                }
            )

        artifact = {
            "pipeline": pipeline,
            "algorithm": req.algorithm,
            "display_name": ALGORITHM_DISPLAY_NAMES[req.algorithm],
            "target": req.target,
            "feature_names": dataset.feature_names,
            "sensor_channels": dataset.sensor_channels,
            "label_map": dataset.label_map,
            "train_means": train_means,
            "train_stds": train_stds,
            "sample_test_windows": sample_test_windows,
        }
        joblib.dump(artifact, self._model_path(req.algorithm), compress=3)

        result_entry = {
            "algorithm": req.algorithm,
            "display_name": ALGORITHM_DISPLAY_NAMES[req.algorithm],
            "target": req.target,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_time_sec": elapsed,
            "hyperparameters": used_hp,
            "split_strategy": req.split_strategy,
            "split_description": split.split_description,
            "sensor_group": req.sensor_group,
            "num_features": len(dataset.feature_names),
            "num_sensor_channels": len(dataset.sensor_channels),
            "window_size": req.window_size,
            "overlap": req.overlap,
            "train_windows": int(len(X_train)),
            "test_windows": int(len(split.X_test)),
            "sampling_note": sampling_note,
            **metrics,
            # Store compact summary of sample windows (without dumping 144 floats per sample in registry JSON? Wait: 25*144 is tiny ~60KB, convenient for UI)
            "sample_test_windows": [
                {
                    "sample_index": w["sample_index"],
                    "session_id": w["session_id"],
                    "window_index": w["window_index"],
                    "actual_label": w["actual_label"],
                    "preview_features": dict(list(w["features"].items())[:8]),
                }
                for w in sample_test_windows
            ],
        }

        registry = self.load_registry()
        registry[req.algorithm] = result_entry
        self._save_registry(registry)

        return result_entry

    def get_results(self) -> dict[str, Any]:
        """Return all persisted evaluation results and identify the best model by Macro F1-score."""
        registry = self.load_registry()
        valid_results = {
            algo: res
            for algo, res in registry.items()
            if self._model_path(algo).is_file()  # type: ignore[arg-type]
        }

        best_model = None
        if valid_results:
            best_algo = max(
                valid_results.keys(),
                key=lambda k: valid_results[k].get("f1_macro", 0.0),
            )
            best_model = valid_results[best_algo]["display_name"]

        return {
            "best_model": best_model,
            "best_metric": "f1_macro",
            "metric_explanations": METRIC_EXPLANATIONS,
            "results": valid_results,
        }


model_service = ModelService()
