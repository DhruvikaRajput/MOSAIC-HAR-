"""Missing-data SML experiment endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from app.config import DatasetNotFoundError
from app.experiments import run_missing_data_experiment
from app.schemas import MissingDataExperimentRequest, MissingDataExperimentResponse

router = APIRouter(tags=["experiments"])


@router.post("/experiments/missing-data", response_model=MissingDataExperimentResponse)
def missing_data_experiment_endpoint(req: MissingDataExperimentRequest) -> dict[str, Any]:
    try:
        return run_missing_data_experiment(req)
    except DatasetNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Experiment failed: {exc}") from exc
