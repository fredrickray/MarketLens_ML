from __future__ import annotations

import numpy as np

from app.features.builder import FeatureVector
from app.schemas.predict import RecommendationAction


def build_explanation(
    *,
    symbol: str,
    action: RecommendationAction,
    confidence: float,
    features: FeatureVector,
    importances: np.ndarray,
    context_summary: str,
) -> tuple[str, list[str]]:
    contributions = features.values * importances
    ranked = sorted(
        zip(features.names, contributions, features.values, strict=True),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    top = ranked[:3]
    driver_bits = []
    used_features: list[str] = []
    for name, contribution, raw_value in top:
        direction = "positive" if contribution >= 0 else "negative"
        driver_bits.append(f"{name} ({direction}, value={raw_value:.4f})")
        used_features.append(name)

    drivers = ", ".join(driver_bits)
    explanation = (
        f"Model recommendation for {symbol.upper()} is {action.value} "
        f"with {confidence:.0%} confidence ({context_summary}). "
        f"Primary drivers: {drivers}."
    )
    return explanation, used_features
