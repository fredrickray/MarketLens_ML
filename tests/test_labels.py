from app.labels.labeling import assign_label
from app.schemas.predict import RecommendationAction


def test_assign_label_thresholds():
    assert assign_label(0.03) == RecommendationAction.BUY
    assert assign_label(-0.03) == RecommendationAction.AVOID
    assert assign_label(0.005) == RecommendationAction.HOLD
