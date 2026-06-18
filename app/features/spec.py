"""Feature contract v1 — keep in sync with training pipeline and model metadata."""

FEATURE_SET_VERSION = "v1"
MIN_HISTORY_BARS = 21

FEATURE_NAMES: tuple[str, ...] = (
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_20d",
    "volume_ratio_5d",
    "price_vs_sma_20",
    "momentum_10d",
)
