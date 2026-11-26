"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from app.config import DatasetNotFoundError, settings
from app.data_loader import dataset_repo
from app.model_trainer import model_service
from app.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    dataset_available = False
    sessions_detected = 0
    dataset_message = "Dataset located and ready."

    try:
        _, _, sessions = dataset_repo.get_metadata()
        dataset_available = True
        sessions_detected = len(sessions)
        dataset_message = f"Detected {sessions_detected} recording sessions across OPPORTUNITY++ dataset."
    except (DatasetNotFoundError, FileNotFoundError) as exc:
        dataset_message = str(exc)

    return HealthResponse(
        status="ok" if dataset_available else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        dataset_available=dataset_available,
        dataset_message=dataset_message,
        sessions_detected=sessions_detected,
        trained_models=model_service.list_trained_models(),
    )
