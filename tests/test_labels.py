from app.labels.labeling import (
    assign_label,
    assign_label_vol_scaled,
    volatility_band,
)
from app.schemas.predict import RecommendationAction


def test_assign_label_thresholds():
    assert assign_label(0.03) == RecommendationAction.BUY
    assert assign_label(-0.03) == RecommendationAction.AVOID
    assert assign_label(0.005) == RecommendationAction.HOLD


def test_vol_scaled_label_uses_band():
    # daily_vol 2%, horizon 20, default k=0.3 -> band = 0.3 * 0.02 * sqrt(20) ~= 0.0268
    band = volatility_band(0.02, 20)
    assert 0.02 < band < 0.04
    assert assign_label_vol_scaled(band + 0.01, 0.02, 20) == RecommendationAction.BUY
    assert assign_label_vol_scaled(-band - 0.01, 0.02, 20) == RecommendationAction.AVOID
    assert assign_label_vol_scaled(0.0, 0.02, 20) == RecommendationAction.HOLD


def test_vol_scaled_label_has_floor():
    # near-zero volatility falls back to MIN_BAND, not a degenerate 0 band
    assert volatility_band(0.0, 20) >= 0.01
