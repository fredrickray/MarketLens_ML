from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.features.builder import build_features
from app.features.spec import FEATURE_NAMES, MIN_HISTORY_BARS
from app.labels.labeling import (
    DEFAULT_BAND_K,
    assign_label_vol_scaled,
    daily_volatility,
    forward_return,
)
from app.schemas.predict import RecommendationAction, TimeHorizon


@dataclass(frozen=True)
class DatasetManifest:
    rows: int
    symbols: list[str]
    label_distribution: dict[str, int]
    feature_set_version: str
    horizon: str


def rows_from_price_series(
    symbol: str,
    prices: list[float],
    volumes: list[float],
    *,
    horizon: TimeHorizon = TimeHorizon.MEDIUM,
    band_k: float = DEFAULT_BAND_K,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    horizon_days = {TimeHorizon.SHORT: 5, TimeHorizon.MEDIUM: 20, TimeHorizon.LONG: 60}[
        horizon
    ]

    min_len = MIN_HISTORY_BARS + horizon_days + 1
    if len(prices) < min_len:
        return rows

    for end_idx in range(MIN_HISTORY_BARS, len(prices) - horizon_days):
        window_prices = prices[: end_idx + 1]
        window_volumes = volumes[: end_idx + 1]
        future_prices = prices[end_idx : end_idx + horizon_days + 1]
        fwd = forward_return(future_prices, horizon_days)
        vol = daily_volatility(window_prices)
        label = assign_label_vol_scaled(fwd, vol, horizon_days, k=band_k)
        features = build_features(window_prices, window_volumes)

        row: dict[str, object] = {
            "symbol": symbol.upper(),
            "end_index": end_idx,
            "horizon": horizon.value,
            "label": label.value,
            "forward_return": fwd,
        }
        for name, value in features.as_dict().items():
            row[name] = value
        rows.append(row)

    return rows


def build_dataframe(rows: list[dict[str, object]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["symbol", "horizon", "label", *FEATURE_NAMES])
    return pd.DataFrame(rows)


def generate_synthetic_series(
    *,
    length: int = 260,
    seed: int = 42,
    start_price: float = 100.0,
) -> tuple[list[float], list[float]]:
    rng = np.random.default_rng(seed)
    returns = rng.normal(0.0008, 0.018, size=length)
    prices = [start_price]
    for r in returns:
        prices.append(max(1.0, prices[-1] * (1.0 + r)))

    volumes = rng.integers(800_000, 2_500_000, size=length + 1).astype(float).tolist()
    return prices, volumes


def build_synthetic_dataset(
    symbols: list[str] | None = None,
    *,
    horizon: TimeHorizon = TimeHorizon.MEDIUM,
    band_k: float = DEFAULT_BAND_K,
) -> pd.DataFrame:
    symbols = symbols or ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]
    all_rows: list[dict[str, object]] = []
    for idx, symbol in enumerate(symbols):
        prices, volumes = generate_synthetic_series(seed=42 + idx)
        all_rows.extend(
            rows_from_price_series(
                symbol, prices, volumes, horizon=horizon, band_k=band_k
            )
        )
    return build_dataframe(all_rows)


def time_split(
    df: pd.DataFrame,
    *,
    test_ratio: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, df
    ordered = df.sort_values(["symbol", "end_index"]).reset_index(drop=True)
    split_at = int(len(ordered) * (1.0 - test_ratio))
    return ordered.iloc[:split_at].copy(), ordered.iloc[split_at:].copy()


def manifest_from_df(df: pd.DataFrame, feature_set_version: str) -> DatasetManifest:
    labels = df["label"].value_counts().to_dict() if not df.empty else {}
    return DatasetManifest(
        rows=len(df),
        symbols=sorted(df["symbol"].unique().tolist()) if not df.empty else [],
        label_distribution={str(k): int(v) for k, v in labels.items()},
        feature_set_version=feature_set_version,
        horizon=str(df["horizon"].iloc[0]) if not df.empty else "medium",
    )


def save_processed(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def load_processed(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def label_to_int(label: str) -> int:
    mapping = {action.value: idx for idx, action in enumerate(RecommendationAction)}
    return mapping[label]
