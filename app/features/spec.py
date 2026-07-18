"""Feature contract v2 — keep in sync with training pipeline and model metadata."""

FEATURE_SET_VERSION = "v2"
MIN_HISTORY_BARS = 21

FEATURE_NAMES: tuple[str, ...] = (
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "volatility_20d",
    "volume_ratio_5d",
    "price_vs_sma_20",
    "rsi_14",
    "sma_5_vs_sma_20",
    "vol_ratio_5_20",
    "volume_trend_5_20",
)
