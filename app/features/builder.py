from dataclasses import dataclass

import numpy as np

from app.features.errors import InsufficientHistoryError
from app.features.spec import FEATURE_NAMES, FEATURE_SET_VERSION, MIN_HISTORY_BARS


@dataclass(frozen=True)
class FeatureVector:
    values: np.ndarray
    names: tuple[str, ...] = FEATURE_NAMES
    version: str = FEATURE_SET_VERSION

    def as_dict(self) -> dict[str, float]:
        return {name: float(value) for name, value in zip(self.names, self.values, strict=True)}


def _safe_return(prices: np.ndarray, lookback: int) -> float:
    if len(prices) <= lookback:
        return 0.0
    start = prices[-(lookback + 1)]
    end = prices[-1]
    if start == 0:
        return 0.0
    return float((end - start) / start)


def _volatility(prices: np.ndarray, window: int) -> float:
    if len(prices) < window + 1:
        return 0.0
    segment = prices[-(window + 1) :]
    returns = np.diff(segment) / np.maximum(segment[:-1], 1e-12)
    return float(np.std(returns))


def build_features(prices: list[float], volume: list[float]) -> FeatureVector:
    price_arr = np.asarray(prices, dtype=np.float64)
    volume_arr = np.asarray(volume, dtype=np.float64)

    if len(price_arr) < MIN_HISTORY_BARS:
        msg = f"At least {MIN_HISTORY_BARS} price bars required, got {len(price_arr)}"
        raise InsufficientHistoryError(msg)
    if len(volume_arr) != len(price_arr):
        msg = "volume length must match prices length"
        raise ValueError(msg)

    sma_20 = float(np.mean(price_arr[-20:]))
    vol_mean_5 = float(np.mean(volume_arr[-5:]))
    latest_volume = float(volume_arr[-1])
    latest_price = float(price_arr[-1])

    values = np.array(
        [
            _safe_return(price_arr, 1),
            _safe_return(price_arr, 5),
            _safe_return(price_arr, 10),
            _safe_return(price_arr, 20),
            _volatility(price_arr, 20),
            0.0 if vol_mean_5 == 0 else latest_volume / vol_mean_5,
            0.0 if sma_20 == 0 else (latest_price / sma_20) - 1.0,
            _safe_return(price_arr, 10),
        ],
        dtype=np.float64,
    )

    # Replace non-finite values for model stability
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return FeatureVector(values=values)
