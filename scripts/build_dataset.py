#!/usr/bin/env python3
"""Build processed training dataset (synthetic by default, yfinance optional)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.features.spec import FEATURE_SET_VERSION
from app.labels.labeling import DEFAULT_BAND_K
from app.training.dataset import (
    build_synthetic_dataset,
    manifest_from_df,
    save_processed,
    time_split,
)


def _try_yfinance_dataset(symbols: list[str], band_k: float) -> object | None:
    try:
        import yfinance as yf
    except ImportError:
        return None

    from app.training.dataset import build_dataframe, rows_from_price_series

    rows: list[dict[str, object]] = []
    for symbol in symbols:
        ticker = yf.Ticker(symbol)
        history = ticker.history(period="5y", auto_adjust=True)
        if history.empty:
            continue
        prices = history["Close"].astype(float).tolist()
        volumes = history["Volume"].astype(float).tolist()
        rows.extend(rows_from_price_series(symbol, prices, volumes, band_k=band_k))
    if not rows:
        return None
    return build_dataframe(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MarketLens ML dataset")
    parser.add_argument(
        "--symbols",
        default="AAPL,MSFT,GOOGL,AMZN,NVDA,META,TSLA",
        help="Comma-separated tickers",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "data/processed/training.parquet"),
    )
    parser.add_argument(
        "--manifest",
        default=str(PROJECT_ROOT / "data/processed/manifest.json"),
    )
    parser.add_argument(
        "--source",
        choices=["auto", "synthetic", "yfinance"],
        default="auto",
    )
    parser.add_argument(
        "--band-k",
        type=float,
        default=DEFAULT_BAND_K,
        help="Volatility-band factor for labeling (lower = fewer HOLD, more BUY/AVOID)",
    )
    args = parser.parse_args()

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    df = None
    source = args.source

    if source in {"auto", "yfinance"}:
        df = _try_yfinance_dataset(symbols, args.band_k)
        if df is not None:
            source = "yfinance"

    if df is None:
        source = "synthetic"
        df = build_synthetic_dataset(symbols, band_k=args.band_k)

    train_df, test_df = time_split(df)
    output_path = Path(args.output)
    save_processed(df, output_path)
    save_processed(train_df, output_path.with_name("train.parquet"))
    save_processed(test_df, output_path.with_name("test.parquet"))

    manifest = manifest_from_df(df, FEATURE_SET_VERSION)
    manifest_payload = {
        **manifest.__dict__,
        "source": source,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "output": str(output_path),
    }
    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(args.manifest).write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    print(f"Dataset built from {source}: {len(df)} rows -> {output_path}")
    print(f"Label band_k={args.band_k}  distribution:")
    dist = df["label"].value_counts().to_dict()
    total = max(len(df), 1)
    for label in ("buy", "hold", "avoid"):
        count = dist.get(label, 0)
        print(f"  {label:>5}: {count:>6} ({count / total:6.1%})")


if __name__ == "__main__":
    main()
