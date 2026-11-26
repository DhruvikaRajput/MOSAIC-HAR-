"""Tests for dataset parsing, summary statistics, preview, activities, and sensor plotting."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import DatasetNotFoundError, resolve_dataset_dir
from app.data_loader import dataset_repo


def test_resolve_dataset_dir_invalid_raises() -> None:
    with pytest.raises(DatasetNotFoundError):
        resolve_dataset_dir("non_existent_dataset_path_12345")


def test_dataset_metadata_and_column_deduplication() -> None:
    cols_meta, legend, sessions = dataset_repo.get_metadata()
    assert len(cols_meta) == 250
    names = [c["name"] for c in cols_meta]
    assert len(set(names)) == 250  # deduplicated object accX/Y/Z
    assert "Locomotion" in legend
    assert set(legend["Locomotion"].values()) >= {"Stand", "Walk", "Sit", "Lie"}
    assert len(sessions) == 24


def test_dataset_summary_endpoint(client: TestClient) -> None:
    resp = client.get("/api/dataset/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sensor_files_count"] == 24
    assert data["total_rows"] == 869387
    assert data["participants"] == ["S1", "S2", "S3", "S4"]
    assert data["primary_target"] == "Locomotion"
    assert data["overall_missing_pct"] > 0
    assert len(data["activity_distribution"]["Locomotion"]) >= 4


def test_dataset_preview_and_filters(client: TestClient) -> None:
    resp = client.get("/api/dataset/preview?session_id=S1-ADL1&page=1&page_size=10&activity_filter=Walk")
    assert resp.status_code == 200
    data = resp.json()
    assert data["session_id"] == "S1-ADL1"
    assert len(data["rows"]) == 10
    assert data["filtered_rows_count"] > 0
    assert "Locomotion" in data["columns"]


def test_dataset_preview_invalid_session(client: TestClient) -> None:
    resp = client.get("/api/dataset/preview?session_id=INVALID_SESSION")
    assert resp.status_code == 404


def test_dataset_sensors_and_plot(client: TestClient) -> None:
    sensors_resp = client.get("/api/dataset/sensors")
    assert sensors_resp.status_code == 200
    sensors_data = sensors_resp.json()
    assert sensors_data["total_channels"] == 242
    assert len(sensors_data["default_training_channels"]) == 18

    plot_resp = client.get(
        "/api/sensors/plot?session_id=S1-ADL1&channel=InertialMeasurementUnit%20BACK%20accX&max_points=120"
    )
    assert plot_resp.status_code == 200
    plot_data = plot_resp.json()
    assert len(plot_data["points"]) <= 120
    assert plot_data["stats"]["sample_count"] > 0
    assert plot_data["stats"]["mean"] is not None


def test_dataset_distribution_and_activities(client: TestClient) -> None:
    dist_resp = client.get("/api/dataset/distribution?target_track=Locomotion")
    assert dist_resp.status_code == 200
    assert len(dist_resp.json()["distribution"]) >= 4

    act_resp = client.get("/api/dataset/activities")
    assert act_resp.status_code == 200
    assert "HL_Activity" in act_resp.json()["tracks"]
