"""Configuration and environment management for OPPORTUNITY++ Activity Recognition Studio."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


def _load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(BACKEND_DIR / ".env")


class DatasetNotFoundError(FileNotFoundError):
    """Raised when the OPPORTUNITY++ dataset directory cannot be located or validated."""


def _is_valid_opportunity_root(candidate: Path) -> bool:
    """Return True when a directory looks like the OPPORTUNITY++ root."""
    return (
        candidate.is_dir()
        and (candidate / "column_names.txt").is_file()
        and (candidate / "label_legend.txt").is_file()
        and (candidate / "data").is_dir()
    )


def resolve_dataset_dir(explicit_dir: str | None = None) -> Path:
    """Resolve and validate the dataset directory from env configuration or known workspace layouts."""
    configured = explicit_dir if explicit_dir is not None else os.getenv("DATASET_DIR", "").strip()
    if configured:
        raw_path = Path(configured)
        candidates = (
            [raw_path]
            if raw_path.is_absolute()
            else [
                (BACKEND_DIR / raw_path).resolve(),
                (PROJECT_ROOT / raw_path).resolve(),
            ]
        )
        for cand in candidates:
            if _is_valid_opportunity_root(cand):
                return cand
            nested = cand / "Opportunity++"
            if _is_valid_opportunity_root(nested):
                return nested
        raise DatasetNotFoundError(
            f"Configured DATASET_DIR='{configured}' does not contain a valid OPPORTUNITY++ dataset "
            f"(expected column_names.txt, label_legend.txt, and data/ inside one of: "
            f"{', '.join(str(c) for c in candidates)}). "
            f"Place the Opportunity++ directory at that location or update DATASET_DIR in backend/.env."
        )

    fallback_candidates = [
        PROJECT_ROOT / "data" / "opportunity++" / "Opportunity++",
        PROJECT_ROOT / "data" / "Opportunity++",
        PROJECT_ROOT / "dataset" / "Opportunity++",
        PROJECT_ROOT / "dataset",
    ]
    for cand in fallback_candidates:
        if _is_valid_opportunity_root(cand):
            return cand

    raise DatasetNotFoundError(
        "OPPORTUNITY++ dataset not found. Set DATASET_DIR in backend/.env (for example: "
        "DATASET_DIR=../data/opportunity++/Opportunity++) and ensure column_names.txt, "
        "label_legend.txt, and data/ exist in that directory."
    )


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = "OPPORTUNITY++ Activity Recognition Studio"
    app_version: str = "1.0.0"
    api_prefix: str = "/api"
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))
    default_window_size: int = int(os.getenv("DEFAULT_WINDOW_SIZE", "60"))
    default_overlap: float = float(os.getenv("DEFAULT_OVERLAP", "0.5"))
    default_target: str = os.getenv("DEFAULT_TARGET", "Locomotion")
    max_svm_train_samples: int = int(os.getenv("MAX_SVM_TRAIN_SAMPLES", "6000"))
    saved_models_dir: Path = (
        Path(os.getenv("SAVED_MODELS_DIR"))
        if os.getenv("SAVED_MODELS_DIR")
        else BACKEND_DIR / "saved_models"
    )
    cors_origins: tuple[str, ...] = tuple(
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
        ).split(",")
        if origin.strip()
    )

    @property
    def dataset_dir(self) -> Path:
        return resolve_dataset_dir()


settings = Settings()
settings.saved_models_dir.mkdir(parents=True, exist_ok=True)
