from __future__ import annotations

import numpy as np

from app.schemas.predict import PredictContext, RecommendationAction, TimeHorizon


def _normalize(probabilities: np.ndarray) -> np.ndarray:
    total = probabilities.sum()
    if total <= 0:
        return np.full_like(probabilities, 1.0 / len(probabilities))
    return probabilities / total


def apply_context_policy(
    probabilities: np.ndarray,
    classes: list[str],
    context: PredictContext | None,
) -> tuple[RecommendationAction, float, np.ndarray]:
    class_index = {name: idx for idx, name in enumerate(classes)}
    adjusted = probabilities.astype(np.float64).copy()

    horizon = context.time_horizon if context else TimeHorizon.MEDIUM
    risk = context.risk_tolerance if context else "medium"

    buy_idx = class_index[RecommendationAction.BUY.value]
    hold_idx = class_index[RecommendationAction.HOLD.value]
    avoid_idx = class_index[RecommendationAction.AVOID.value]

    if horizon == TimeHorizon.SHORT:
        adjusted[buy_idx] *= 0.95
        adjusted[avoid_idx] *= 1.05
    elif horizon == TimeHorizon.LONG:
        adjusted[buy_idx] *= 1.08
        adjusted[avoid_idx] *= 0.92

    if risk == "low":
        adjusted[buy_idx] *= 0.82
        adjusted[avoid_idx] *= 1.12
        adjusted[hold_idx] *= 1.05
    elif risk == "high":
        adjusted[buy_idx] *= 1.12
        adjusted[avoid_idx] *= 0.88

    adjusted = _normalize(adjusted)
    best_idx = int(np.argmax(adjusted))
    action = RecommendationAction(classes[best_idx])
    confidence = float(adjusted[best_idx])
    return action, confidence, adjusted
