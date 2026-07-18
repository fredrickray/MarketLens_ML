import numpy as np

from app.schemas.predict import RecommendationAction, TimeHorizon

LABEL_CLASSES: tuple[RecommendationAction, ...] = (
    RecommendationAction.BUY,
    RecommendationAction.HOLD,
    RecommendationAction.AVOID,
)

HORIZON_FORWARD_DAYS: dict[TimeHorizon, int] = {
    TimeHorizon.SHORT: 5,
    TimeHorizon.MEDIUM: 20,
    TimeHorizon.LONG: 60,
}

DEFAULT_BUY_THRESHOLD = 0.02
DEFAULT_AVOID_THRESHOLD = -0.02


def forward_return(prices: list[float], horizon_days: int) -> float:
    if len(prices) <= horizon_days:
        return 0.0
    start = prices[-(horizon_days + 1)]
    end = prices[-1]
    if start == 0:
        return 0.0
    return (end - start) / start


def assign_label(
    fwd_return: float,
    *,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    avoid_threshold: float = DEFAULT_AVOID_THRESHOLD,
) -> RecommendationAction:
    if fwd_return >= buy_threshold:
        return RecommendationAction.BUY
    if fwd_return <= avoid_threshold:
        return RecommendationAction.AVOID
    return RecommendationAction.HOLD


# Volatility-scaled labeling --------------------------------------------------
#
# A fixed +/-2% band over a 20-day horizon mislabels low- and high-volatility
# stocks the same way and leaves HOLD ill-defined. Instead we label a move as
# BUY/AVOID only when it exceeds a fraction of the stock's own typical movement
# over the horizon, so classes stay balanced and HOLD means "within noise".

DEFAULT_BAND_K = 0.3
MIN_BAND = 0.01


def daily_volatility(prices: list[float], window: int = 20) -> float:
    if len(prices) < window + 1:
        return 0.0
    segment = np.asarray(prices[-(window + 1) :], dtype=np.float64)
    returns = np.diff(segment) / np.maximum(segment[:-1], 1e-12)
    return float(np.std(returns))


def volatility_band(daily_vol: float, horizon_days: int, k: float = DEFAULT_BAND_K) -> float:
    horizon_vol = daily_vol * (horizon_days**0.5)
    return max(k * horizon_vol, MIN_BAND)


def assign_label_vol_scaled(
    fwd_return: float,
    daily_vol: float,
    horizon_days: int,
    *,
    k: float = DEFAULT_BAND_K,
) -> RecommendationAction:
    band = volatility_band(daily_vol, horizon_days, k)
    if fwd_return >= band:
        return RecommendationAction.BUY
    if fwd_return <= -band:
        return RecommendationAction.AVOID
    return RecommendationAction.HOLD
