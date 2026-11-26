# System Architecture

## Overview

OPPORTUNITY++ Activity Recognition Studio follows a decoupled two-tier local architecture with zero external database dependencies:

1. **Frontend (`frontend/`)**: React 18 + TypeScript + Vite + Tailwind CSS + Recharts single-page analytics workbench communicating over HTTP/JSON via a centralized Axios API client (`src/api/client.ts`).
2. **Backend (`backend/app/`)**: FastAPI + Uvicorn REST service performing lazy, cached dataset ingestion (`data_loader.py`), contiguous sliding-window feature extraction (`feature_engineering.py`), leakage-free preprocessing (`preprocessing.py`), classifier training and joblib persistence (`model_trainer.py`), evaluation (`evaluation.py`), inference (`prediction.py`), and missing-data simulations (`experiments.py`).
3. **Local Persistence (`backend/saved_models/`)**: Stores serialized `scikit-learn` pipelines (`model_<algo>.joblib`), evaluation metadata (`results_registry.json`), and a dataset summary cache (`dataset_summary_cache.json`) keyed to the configured dataset directory.

## Architecture Diagram

```mermaid
flowchart LR
    DS["OPPORTUNITY++ Dataset\n(24 sessions, 30 Hz ASCII logs)"] --> DL["data_loader.py\nParser & Summary Cache"]
    DL --> FE["feature_engineering.py\nSliding Windows + 8 Stats/ch"]
    FE --> PP["preprocessing.py\nSubject/Session Holdout + Imputer + Scaler"]
    PP --> MT["model_trainer.py\nDT / RF / SVM / KNN"]
    MT --> SM["saved_models/\n.joblib + results_registry.json"]
    SM --> PR["prediction.py\nInference + Z-Score Explanations"]
    DL --> EXP["experiments.py\nMCAR 5-30% Dropout Simulation"]
    DL & MT & PR & EXP --> API["FastAPI Routers (/api/*)"]
    API <--> UI["React + Vite + Recharts Studio (:5173)"]
```

## Security & Path Safety

- Dataset location is controlled via `DATASET_DIR` in `backend/.env` and validated against `column_names.txt`, `label_legend.txt`, and `data/`.
- API endpoints accept logical identifiers (`session_id`, `channel`, `algorithm`) rather than filesystem paths, preventing arbitrary local filesystem traversal.
- CORS is restricted to configured local Vite origins (`http://localhost:5173`, `http://127.0.0.1:5173`, etc.).
