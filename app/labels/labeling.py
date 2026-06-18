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
