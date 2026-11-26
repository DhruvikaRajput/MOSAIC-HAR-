"""Dataset inspection, preview, distribution, and sensor plotting endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.config import DatasetNotFoundError
from app.data_loader import dataset_repo, get_sensor_channel_names
from app.schemas import (
    ActivitiesResponse,
    DatasetPreviewResponse,
    DatasetSummaryResponse,
    SensorPlotResponse,
    SensorsListResponse,
)

router = APIRouter(tags=["dataset"])


def _handle_dataset_error(exc: Exception) -> HTTPException:
    if isinstance(exc, DatasetNotFoundError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, KeyError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (ValueError, FileNotFoundError)):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail=f"Dataset processing error: {exc}")


@router.get("/dataset/summary", response_model=DatasetSummaryResponse)
def get_dataset_summary(force_refresh: bool = Query(default=False)) -> dict[str, Any]:
    try:
        return dataset_repo.get_summary(force_recompute=force_refresh)
    except Exception as exc:
        raise _handle_dataset_error(exc) from exc


@router.get("/dataset/preview", response_model=DatasetPreviewResponse)
def get_dataset_preview(
    session_id: str = Query(default="S1-ADL1"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=5, le=100),
    search: str = Query(default=""),
    activity_filter: str = Query(default=""),
    target_track: str = Query(default="Locomotion"),
    category_filter: str = Query(default="All"),
) -> dict[str, Any]:
    try:
        return dataset_repo.get_preview(
            session_id=session_id,
            page=page,
            page_size=page_size,
            search=search,
            activity_filter=activity_filter,
            target_track=target_track,
            category_filter=category_filter,
        )
    except Exception as exc:
        raise _handle_dataset_error(exc) from exc


@router.get("/dataset/activities", response_model=ActivitiesResponse)
def get_dataset_activities(
    target_track: str = Query(default="Locomotion"),
) -> dict[str, Any]:
    try:
        summary = dataset_repo.get_summary()
        _, legend, _ = dataset_repo.get_metadata()
        return {
            "target_track": target_track,
            "tracks": summary["activity_distribution"],
            "label_legend": legend,
        }
    except Exception as exc:
        raise _handle_dataset_error(exc) from exc


@router.get("/dataset/sensors", response_model=SensorsListResponse)
def get_dataset_sensors() -> dict[str, Any]:
    try:
        summary = dataset_repo.get_summary()
        cols_meta, _, _ = dataset_repo.get_metadata()
        sensor_channels = summary["all_channels_missing"][1:]  # exclude MILLISEC
        categories: dict[str, int] = {}
        for ch in sensor_channels:
            cat = ch["category"]
            categories[cat] = categories.get(cat, 0) + 1
        default_channels = get_sensor_channel_names(cols_meta, "body_wearable")
        return {
            "total_channels": len(sensor_channels),
            "categories": categories,
            "default_training_channels": default_channels,
            "channels": sensor_channels,
        }
    except Exception as exc:
        raise _handle_dataset_error(exc) from exc


@router.get("/dataset/distribution")
def get_dataset_distribution(
    target_track: str = Query(default="Locomotion"),
) -> dict[str, Any]:
    try:
        summary = dataset_repo.get_summary()
        tracks = summary["activity_distribution"]
        if target_track not in tracks:
            raise ValueError(
                f"Unknown target_track '{target_track}'. Available tracks: {list(tracks.keys())}"
            )
        return {
            "target_track": target_track,
            "total_rows": summary["total_rows"],
            "distribution": tracks[target_track],
            "all_tracks": tracks,
            "sessions": summary["sessions"],
        }
    except Exception as exc:
        raise _handle_dataset_error(exc) from exc


@router.get("/sensors/plot", response_model=SensorPlotResponse)
def get_sensor_plot(
    session_id: str = Query(default="S1-ADL1"),
    channel: str = Query(default="InertialMeasurementUnit BACK accX"),
    target_track: str = Query(default="Locomotion"),
    activity_filter: str | None = Query(default=None),
    start_idx: int = Query(default=0, ge=0),
    end_idx: int | None = Query(default=None, ge=1),
    max_points: int = Query(default=600, ge=50, le=2000),
) -> dict[str, Any]:
    try:
        return dataset_repo.get_sensor_plot(
            session_id=session_id,
            channel=channel,
            target_track=target_track,
            activity_filter=activity_filter,
            start_idx=start_idx,
            end_idx=end_idx,
            max_points=max_points,
        )
    except Exception as exc:
        raise _handle_dataset_error(exc) from exc
