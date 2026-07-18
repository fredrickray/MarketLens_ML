from __future__ import annotations

import numpy as np

from app.schemas.predict import PredictContext, RecommendationAction, TimeHorizon

# Default decision band around P(up)=0.5. Inside the band -> HOLD (low conviction);
# above buy_threshold -> BUY; below avoid_threshold -> AVOID.
DEFAULT_BUY_THRESHOLD = 0.55
DEFAULT_AVOID_THRESHOLD = 0.45


def _p_up(probabilities: np.ndarray, classes: list[str]) -> float:
    if "up" in classes:
        return float(probabilities[classes.index("up")])
    # Defensive fallback: assume binary [down, up] ordering.
    return float(probabilities[-1])


def apply_context_policy(
    probabilities: np.ndarray,
    classes: list[str],
    context: PredictContext | None,
    *,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    avoid_threshold: float = DEFAULT_AVOID_THRESHOLD,
) -> tuple[RecommendationAction, float, np.ndarray]:
    """Map a binary up/down probability to a buy/hold/avoid recommendation.

    Context (time horizon + risk tolerance) shifts the decision thresholds rather
    than the probability, so the underlying model output stays interpretable.
    """
    p_up = _p_up(probabilities, classes)

    horizon = context.time_horizon if context else TimeHorizon.MEDIUM
    risk = context.risk_tolerance if context else "medium"

    buy_t = buy_threshold
    avoid_t = avoid_threshold

    # Shorter horizons are noisier -> demand stronger up-signal and avoid sooner.
    if horizon == TimeHorizon.SHORT:
        buy_t += 0.03
        avoid_t += 0.03
    elif horizon == TimeHorizon.LONG:
        buy_t -= 0.03
        avoid_t -= 0.03

    # Risk tolerance widens/narrows the bar for committing to a BUY.
    if risk == "low":
        buy_t += 0.05
        avoid_t += 0.05
    elif risk == "high":
        buy_t -= 0.05
        avoid_t -= 0.05

    buy_t = float(min(max(buy_t, 0.50), 0.95))
    avoid_t = float(min(max(avoid_t, 0.05), 0.50))

    if p_up >= buy_t:
        action = RecommendationAction.BUY
        confidence = p_up
    elif p_up <= avoid_t:
        action = RecommendationAction.AVOID
        confidence = 1.0 - p_up
    else:
        action = RecommendationAction.HOLD
        confidence = max(p_up, 1.0 - p_up)

    confidence = float(min(max(confidence, 0.0), 1.0))
    return action, confidence, np.array([1.0 - p_up, p_up], dtype=np.float64)
