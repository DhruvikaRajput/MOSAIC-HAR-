"""Tests for ML training, evaluation, prediction, invalid input handling, and missing-data experiment."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.prediction import predict_activity
from app.schemas import PredictRequest


def test_train_predict_and_results(client: TestClient, isolated_models_dir: Path) -> None:
    train_payload = {
        "algorithm": "decision_tree",
        "target": "Locomotion",
        "window_size": 60,
        "overlap": 0.5,
        "split_strategy": "subject_holdout",
        "test_subject": "S4",
        "sensor_group": "body_wearable",
        "max_windows_per_session": 80,
        "hyperparameters": {"dt_max_depth": 8, "dt_min_samples_leaf": 5},
    }
    resp = client.post("/api/models/train", json=train_payload)
    assert resp.status_code == 200
    res = resp.json()
    assert res["algorithm"] == "decision_tree"
    assert res["train_windows"] > 0
    assert res["test_windows"] > 0
    assert 0.0 <= res["accuracy"] <= 1.0
    assert 0.0 <= res["f1_macro"] <= 1.0
    assert len(res["confusion_matrix"]) == len(res["labels"])
    assert (isolated_models_dir / "model_decision_tree.joblib").is_file()

    # Results endpoint
    results_resp = client.get("/api/models/results")
    assert results_resp.status_code == 200
    results_data = results_resp.json()
    assert results_data["best_model"] == "Decision Tree"
    assert "decision_tree" in results_data["results"]

    # Predict on a real held-out test window
    pred_resp = client.post(
        "/api/models/predict",
        json={"algorithm": "decision_tree", "sample_index": 0},
    )
    assert pred_resp.status_code == 200
    pred_data = pred_resp.json()
    assert pred_data["predicted_label"] in res["labels"]
    assert pred_data["actual_label"] in res["labels"]
    assert len(pred_data["top_features"]) == 6

    # Predict on custom features
    custom_pred = predict_activity(
        PredictRequest(
            algorithm="decision_tree",
            features={"ACC_HIP_accX__mean": -50.0, "IMU_BACK_accX__std": 120.0},
        ),
        models_dir=isolated_models_dir,
    )
    assert custom_pred["predicted_label"] in res["labels"]
    assert custom_pred["actual_label"] is None


def test_predict_untrained_model_returns_404(client: TestClient, isolated_models_dir: Path) -> None:
    resp = client.post(
        "/api/models/predict",
        json={"algorithm": "svm", "sample_index": 0},
    )
    assert resp.status_code == 404


def test_invalid_train_payload_returns_422(client: TestClient) -> None:
    resp = client.post(
        "/api/models/train",
        json={"algorithm": "invalid_algo", "window_size": 10},
    )
    assert resp.status_code == 422


def test_missing_data_experiment_endpoint(client: TestClient) -> None:
    payload = {
        "algorithm": "decision_tree",
        "missing_percentages": [0.05, 0.20],
        "imputation_strategies": ["mean", "median", "drop_rows"],
        "target": "Locomotion",
        "window_size": 60,
        "overlap": 0.5,
        "split_strategy": "subject_holdout",
        "test_subject": "S4",
        "max_windows_per_session": 60,
        "random_seed": 42,
    }
    resp = client.post("/api/experiments/missing-data", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert 0.0 <= data["baseline_accuracy"] <= 1.0
    assert len(data["trials"]) == 6  # 2 levels x 3 strategies
    assert data["random_seed"] == 42
