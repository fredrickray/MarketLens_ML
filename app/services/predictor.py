from __future__ import annotations

import logging
import time

from fastapi import HTTPException, status

from app.config import Settings
from app.features.builder import build_features
from app.features.errors import InsufficientHistoryError
from app.inference.context_policy import apply_context_policy
from app.inference.explainer import build_explanation
from app.models.registry import LoadedModel, ModelRegistry
from app.schemas.predict import (
    PredictRequest,
    PredictResponse,
    RecommendationAction,
    TimeHorizon,
)

logger = logging.getLogger(__name__)


class PredictorService:
    def __init__(self, settings: Settings, registry: ModelRegistry) -> None:
        self._settings = settings
        self._registry = registry
        self._model: LoadedModel | None = registry.try_load()

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def model_version(self) -> str:
        if self._model:
            return self._model.metadata.model_version
        return self._settings.ml_model_version

    @property
    def model_metrics(self) -> dict[str, object] | None:
        if not self._model:
            return None
        return self._model.metrics

    def reload_model(self) -> None:
        self._registry._loaded = None  # noqa: SLF001
        self._model = self._registry.try_load()

    def predict(self, request: PredictRequest) -> PredictResponse:
        started = time.perf_counter()
        symbol = request.symbol.upper()

        try:
            features = build_features(
                request.market_data.prices,
                request.market_data.volume,
            )
        except InsufficientHistoryError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=str(exc),
            ) from exc

        if self._model is None:
            if self._settings.ml_use_stub_fallback:
                response = self._stub_predict(request, symbol)
            else:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail="Trained model artifact is not loaded",
                )
        else:
            response = self._model_predict(request, symbol, features)

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "predict symbol=%s action=%s confidence=%.2f model=%s latency_ms=%.1f",
            symbol,
            response.action.value,
            response.confidence,
            response.model_version,
            elapsed_ms,
        )
        return response

    def _horizon_risk(self, request: PredictRequest) -> tuple[str, str]:
        horizon = (
            request.context.time_horizon.value
            if request.context and request.context.time_horizon
            else TimeHorizon.MEDIUM.value
        )
        risk = (
            request.context.risk_tolerance
            if request.context and request.context.risk_tolerance
            else "medium"
        )
        return horizon, risk

    def _context_summary(self, request: PredictRequest) -> str:
        horizon, risk = self._horizon_risk(request)
        return f"horizon={horizon}, risk={risk}"

    def _model_predict(
        self,
        request: PredictRequest,
        symbol: str,
        features,
    ) -> PredictResponse:
        assert self._model is not None
        probabilities = self._model.predict_proba(features.values)
        action, confidence, _adjusted = apply_context_policy(
            probabilities,
            self._model.metadata.classes,
            request.context,
            buy_threshold=self._settings.ml_buy_threshold,
            avoid_threshold=self._settings.ml_avoid_threshold,
        )
        horizon, risk = self._horizon_risk(request)
        explanation, used_features = build_explanation(
            symbol=symbol,
            action=action,
            confidence=confidence,
            features=features,
            importances=self._model.feature_importances(),
            horizon=horizon,
            risk=risk,
        )
        return PredictResponse(
            symbol=symbol,
            action=action,
            confidence=round(confidence, 2),
            explanation=explanation,
            model_version=self._model.metadata.model_version,
            features_used=used_features,
        )

    def _stub_predict(self, request: PredictRequest, symbol: str) -> PredictResponse:
        prices = request.market_data.prices
        latest = prices[-1]
        previous = prices[-2] if len(prices) > 1 else latest
        pct = 0.0 if previous == 0 else ((latest - previous) / previous) * 100

        action = RecommendationAction.HOLD
        if pct > 1.5:
            action = RecommendationAction.BUY
        elif pct < -1.5:
            action = RecommendationAction.AVOID

        confidence = min(0.85, max(0.45, abs(pct) / 10 + 0.5))
        return PredictResponse(
            symbol=symbol,
            action=action,
            confidence=round(confidence, 2),
            explanation=(
                f"Stub fallback for {symbol}: recent move {pct:.2f}% "
                f"({self._context_summary(request)}). Train model via scripts/train.py."
            ),
            model_version=self._settings.ml_model_version,
            features_used=["price_delta_pct"],
        )
