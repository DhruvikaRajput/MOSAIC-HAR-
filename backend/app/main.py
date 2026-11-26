"""FastAPI application entry point for OPPORTUNITY++ Activity Recognition Studio."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.routers import dataset, experiments, health, models

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Full-stack Statistical Machine Learning platform for multimodal human activity "
        "recognition using the OPPORTUNITY++ wearable and ambient sensor dataset."
    ),
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix=settings.api_prefix)
app.include_router(dataset.router, prefix=settings.api_prefix)
app.include_router(models.router, prefix=settings.api_prefix)
app.include_router(experiments.router, prefix=settings.api_prefix)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
