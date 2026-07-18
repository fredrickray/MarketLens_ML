import numpy as np

from app.inference.context_policy import apply_context_policy
from app.schemas.predict import PredictContext, RecommendationAction, TimeHorizon

CLASSES = ["down", "up"]


def _proba(p_up: float) -> np.ndarray:
    return np.array([1.0 - p_up, p_up], dtype=np.float64)


def test_high_p_up_maps_to_buy():
    action, confidence, _ = apply_context_policy(_proba(0.8), CLASSES, None)
    assert action == RecommendationAction.BUY
    assert confidence == 0.8


def test_low_p_up_maps_to_avoid():
    action, confidence, _ = apply_context_policy(_proba(0.2), CLASSES, None)
    assert action == RecommendationAction.AVOID
    assert confidence == 0.8


def test_mid_p_up_maps_to_hold():
    action, confidence, _ = apply_context_policy(_proba(0.5), CLASSES, None)
    assert action == RecommendationAction.HOLD
    assert 0 <= confidence <= 1


def test_low_risk_makes_buy_harder():
    # p_up=0.56 is a BUY by default, but low risk raises the bar to 0.60.
    default_action, _, _ = apply_context_policy(_proba(0.56), CLASSES, None)
    low_risk = PredictContext(time_horizon=TimeHorizon.MEDIUM, risk_tolerance="low")
    cautious_action, _, _ = apply_context_policy(_proba(0.56), CLASSES, low_risk)
    assert default_action == RecommendationAction.BUY
    assert cautious_action == RecommendationAction.HOLD
