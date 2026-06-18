import numpy as np
import pytest

from app.features.builder import build_features
from app.features.errors import InsufficientHistoryError
from app.features.spec import FEATURE_NAMES, MIN_HISTORY_BARS


def test_build_features_shape():
    prices = list(np.linspace(100, 120, MIN_HISTORY_BARS))
    volume = [1_000_000] * MIN_HISTORY_BARS
    features = build_features(prices, volume)
    assert features.values.shape == (len(FEATURE_NAMES),)
    assert features.names == FEATURE_NAMES


def test_build_features_requires_min_history():
    with pytest.raises(InsufficientHistoryError):
        build_features([100, 101, 102], [1, 1, 1])
