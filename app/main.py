from contextlib import asynccontextmanager
from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import health, predict
from app.config import get_settings
from app.models.registry import ModelRegistry
from app.services.predictor import PredictorService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    registry = ModelRegistry(settings.artifact_dir)
    predictor = PredictorService(settings, registry)
    app.state.registry = registry
    app.state.predictor = predictor
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="MarketLens ML Service",
        description="Inference API for the MarketLens NestJS product API",
        version="0.2.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if settings.ml_env == "development" else [],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(health.router)
    application.include_router(predict.router)

    return application


app = create_app()
