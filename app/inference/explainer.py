from __future__ import annotations

import numpy as np

from app.features.builder import FeatureVector
from app.schemas.predict import RecommendationAction

# Human-friendly names for the raw model features. Keeps the user-facing
# explanation readable instead of exposing internal feature identifiers.
FEATURE_LABELS: dict[str, str] = {
    "return_1d": "its 1-day price move",
    "return_5d": "its 5-day price trend",
    "return_10d": "its 10-day price trend",
    "return_20d": "its 20-day price trend",
    "volatility_20d": "recent price volatility",
    "volume_ratio_5d": "trading volume vs its 5-day average",
    "price_vs_sma_20": "price relative to its 20-day average",
    "rsi_14": "momentum (RSI)",
    "sma_5_vs_sma_20": "its short- vs medium-term trend",
    "vol_ratio_5_20": "its volatility trend",
    "volume_trend_5_20": "its volume trend",
}

ACTION_SUMMARY: dict[RecommendationAction, str] = {
    RecommendationAction.BUY: (
        "a Buy — the signals lean bullish, with more potential upside than downside"
    ),
    RecommendationAction.HOLD: (
        "a Hold — the signals are mixed, with no clear edge either way right now"
    ),
    RecommendationAction.AVOID: (
        "an Avoid — the signals lean bearish, with more downside risk than upside"
    ),
}


def _confidence_word(confidence: float) -> str:
    if confidence >= 0.75:
        return "high"
    if confidence >= 0.60:
        return "moderate"
    return "low"


def _friendly_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " "))


def _join_drivers(labels: list[str]) -> str:
    if not labels:
        return "a mix of technical signals"
    if len(labels) == 1:
        return labels[0]
    if len(labels) == 2:
        return f"{labels[0]} and {labels[1]}"
    return f"{', '.join(labels[:-1])}, and {labels[-1]}"


def build_explanation(
    *,
    symbol: str,
    action: RecommendationAction,
    confidence: float,
    features: FeatureVector,
    importances: np.ndarray,
    horizon: str = "medium",
    risk: str = "medium",
) -> tuple[str, list[str]]:
    contributions = features.values * importances
    ranked = sorted(
        zip(features.names, contributions, features.values, strict=True),
        key=lambda item: abs(item[1]),
        reverse=True,
    )
    top = ranked[:3]
    used_features: list[str] = [name for name, _contribution, _raw in top]
    driver_labels = [_friendly_label(name) for name in used_features]

    action_summary = ACTION_SUMMARY.get(action, action.value)
    explanation = (
        f"MarketLens rates {symbol.upper()} {action_summary}. "
        f"Confidence is {_confidence_word(confidence)} ({confidence:.0%}), "
        f"based on a {horizon}-term outlook with {risk} risk tolerance. "
        f"The main factors behind this call are {_join_drivers(driver_labels)}."
    )
    return explanation, used_features
