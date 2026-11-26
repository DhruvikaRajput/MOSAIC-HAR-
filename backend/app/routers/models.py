"""Model training, evaluation results, and activity prediction endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import DatasetNotFoundError
from app.model_trainer import model_service
from app.prediction import ModelNotTrainedError, predict_activity
from app.schemas import (
    ModelEvaluationResult,
    ModelsResultsResponse,
    PredictRequest,
    PredictResponse,
    TrainRequest,
)

router = APIRouter(tags=["models"])


@router.post("/models/train", response_model=ModelEvaluationResult)
def train_model_endpoint(req: TrainRequest) -> dict[str, Any]:
    try:
        return model_service.train_model(req)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Training failed: {exc}") from exc


@router.get("/models/results", response_model=ModelsResultsResponse)
def get_models_results() -> dict[str, Any]:
    return model_service.get_results()


@router.post("/models/predict", response_model=PredictResponse)
def predict_activity_endpoint(req: PredictRequest) -> dict[str, Any]:
    try:
        return predict_activity(req, models_dir=model_service.models_dir)
    except ModelNotTrainedError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
