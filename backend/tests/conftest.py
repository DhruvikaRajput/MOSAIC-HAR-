"""Pytest configuration ensuring safe BLAS threading and isolated model artifact directory during tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model_trainer import model_service


@pytest.fixture()
def isolated_models_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect model artifacts to a temporary directory during tests."""
    test_models = tmp_path / "saved_models"
    test_models.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(model_service, "models_dir", test_models)
    return test_models


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)
