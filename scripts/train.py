#!/usr/bin/env python3
"""Train baseline model artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings
from app.training.dataset import (
    build_synthetic_dataset,
    load_processed,
    time_split,
)
from app.training.trainer import train_baseline

get_settings.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MarketLens baseline model")
    parser.add_argument(
        "--data",
        default=str(PROJECT_ROOT / "data/processed/train.parquet"),
        help="Training parquet path",
    )
    parser.add_argument(
        "--test-data",
        default=str(PROJECT_ROOT / "data/processed/test.parquet"),
        help="Test parquet path",
    )
    parser.add_argument(
        "--artifact-dir",
        default=str(PROJECT_ROOT / "models/artifacts/v1"),
    )
    parser.add_argument("--model-version", default="v1")
    parser.add_argument("--rebuild-data", action="store_true")
    args = parser.parse_args()

    train_path = Path(args.data)
    test_path = Path(args.test_data)

    if args.rebuild_data or not train_path.exists() or not test_path.exists():
        full_df = build_synthetic_dataset()
        train_df, test_df = time_split(full_df)
        train_path.parent.mkdir(parents=True, exist_ok=True)
        from app.training.dataset import save_processed

        save_processed(train_df, train_path)
        save_processed(test_df, test_path)

    train_df = load_processed(train_path)
    test_df = load_processed(test_path)
    settings = get_settings()

    result = train_baseline(
        train_df,
        test_df,
        artifact_dir=Path(args.artifact_dir),
        model_version=args.model_version,
    )

    if result.metrics.accuracy < settings.ml_min_accuracy_gate:
        msg = (
            f"Model accuracy {result.metrics.accuracy:.3f} below gate "
            f"{settings.ml_min_accuracy_gate:.3f}"
        )
        raise SystemExit(msg)

    print(json.dumps(
        {
            "artifact_dir": str(result.artifact_dir),
            "model_version": result.model_version,
            "accuracy": result.metrics.accuracy,
            "macro_f1": result.metrics.macro_f1,
            "train_rows": result.train_rows,
            "test_rows": result.test_rows,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
