"""
Stub predictor — mirrors NestJS mock logic until real ML phases.

Replace this module with trained model inference in later phases.
"""

from app.config import Settings
from app.schemas.predict import (
    PredictRequest,
    PredictResponse,
    RecommendationAction,
)


class PredictorService:
    def __init__(self, settings: Settings) -> None:
        self._model_version = settings.ml_model_version

    def predict(self, request: PredictRequest) -> PredictResponse:
        prices = request.market_data.prices
        latest = prices[-1]
        previous = prices[-2] if len(prices) > 1 else latest
        delta = latest - previous
        pct = 0.0 if previous == 0 else (delta / previous) * 100

        action = RecommendationAction.HOLD
        if pct > 1.5:
            action = RecommendationAction.BUY
        elif pct < -1.5:
            action = RecommendationAction.AVOID

        confidence = min(0.85, max(0.45, abs(pct) / 10 + 0.5))
        symbol = request.symbol.upper()

        horizon = request.context.time_horizon.value if request.context and request.context.time_horizon else "medium"
        risk = request.context.risk_tolerance if request.context and request.context.risk_tolerance else "medium"

        explanation = (
            f"Stub analysis for {symbol}: recent price moved {pct:.2f}% vs prior close "
            f"(horizon={horizon}, risk={risk}). Replace with trained model in ML phases."
        )

        return PredictResponse(
            symbol=symbol,
            action=action,
            confidence=round(confidence, 2),
            explanation=explanation,
            model_version=self._model_version,
            features_used=["price_delta_pct"],
        )
