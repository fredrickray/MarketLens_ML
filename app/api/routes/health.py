from fastapi import APIRouter

from app.config import get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    settings = get_settings()
    return {
        "status": "ok",
        "service": "marketlens-ml",
        "environment": settings.ml_env,
        "model_version": settings.ml_model_version,
    }
