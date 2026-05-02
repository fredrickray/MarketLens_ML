#!/usr/bin/env python3
"""Train baseline model artifact."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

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
    parser.add_argument(
        "--rebuild-data",
        action="store_true",
        help="Discard existing parquet and regenerate SYNTHETIC data (noise; debug only)",
    )
    parser.add_argument(
        "--allow-below-gate",
        action="store_true",
        help="Keep the artifact and exit 0 even if accuracy is below the gate",
    )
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

    print(json.dumps(
        {
            "artifact_dir": str(result.artifact_dir),
            "model_version": result.model_version,
            "task": "binary_direction (up vs down)",
            "accuracy": result.metrics.accuracy,
            "baseline_accuracy": result.metrics.baseline_accuracy,
            "roc_auc": result.metrics.roc_auc,
            "macro_f1": result.metrics.macro_f1,
            "per_class": result.metrics.per_class,
            "train_rows": result.train_rows,
            "test_rows": result.test_rows,
        },
        indent=2,
    ))

    if result.metrics.accuracy < settings.ml_min_accuracy_gate:
        msg = (
            f"\nBinary accuracy {result.metrics.accuracy:.3f} is below gate "
            f"{settings.ml_min_accuracy_gate:.3f} "
            f"(majority baseline {result.metrics.baseline_accuracy:.3f}, "
            f"ROC-AUC {result.metrics.roc_auc:.3f}). "
            "Artifact was still written. "
            "Re-run with --allow-below-gate to exit 0, or tune band_k/features."
        )
        if args.allow_below_gate:
            print(msg)
            return
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
