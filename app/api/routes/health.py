from fastapi import APIRouter, Request

from app.config import get_settings
from app.features.spec import FEATURE_SET_VERSION

router = APIRouter(tags=["health"])


@router.get("/health")
def health(request: Request) -> dict:
    settings = get_settings()
    predictor = getattr(request.app.state, "predictor", None)
    model_loaded = bool(predictor and predictor.model_loaded)
    payload: dict[str, object] = {
        "status": "ok" if model_loaded or settings.ml_use_stub_fallback else "degraded",
        "service": "marketlens-ml",
        "environment": settings.ml_env,
        "feature_set_version": FEATURE_SET_VERSION,
        "model_loaded": model_loaded,
        "model_version": predictor.model_version if predictor else settings.ml_model_version,
        "stub_fallback_enabled": settings.ml_use_stub_fallback,
    }
    if predictor and predictor.model_metrics:
        payload["metrics"] = {
            "accuracy": predictor.model_metrics.get("accuracy"),
            "macro_f1": predictor.model_metrics.get("macro_f1"),
        }
    return payload
