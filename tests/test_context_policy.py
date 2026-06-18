import numpy as np
import pytest

from app.inference.context_policy import apply_context_policy
from app.schemas.predict import PredictContext, RecommendationAction, TimeHorizon


def test_context_policy_adjusts_risk():
    probabilities = np.array([0.5, 0.3, 0.2])
    classes = ["buy", "hold", "avoid"]
    context = PredictContext(time_horizon=TimeHorizon.MEDIUM, risk_tolerance="low")
    action, confidence, adjusted = apply_context_policy(probabilities, classes, context)
    assert action in RecommendationAction
    assert 0 <= confidence <= 1
    assert adjusted.sum() == pytest.approx(1.0)
