#!/usr/bin/env python3
"""Evaluate a trained artifact against held-out data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report

from app.config import PROJECT_ROOT
from app.features.spec import FEATURE_NAMES
from app.models.registry import ModelRegistry
from app.training.dataset import load_processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MarketLens model artifact")
    parser.add_argument(
        "--artifact-dir",
        default=str(PROJECT_ROOT / "models/artifacts/v1"),
    )
    parser.add_argument(
        "--test-data",
        default=str(PROJECT_ROOT / "data/processed/test.parquet"),
    )
    args = parser.parse_args()

    registry = ModelRegistry(Path(args.artifact_dir))
    model = registry.load()
    test_df = load_processed(Path(args.test_data))

    x_test = test_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_true = test_df["label"].to_numpy()
    y_pred = model.pipeline.predict(x_test)
    accuracy = float(accuracy_score(y_true, y_pred))
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    payload = {
        "artifact_dir": str(args.artifact_dir),
        "model_version": model.metadata.model_version,
        "test_rows": len(test_df),
        "accuracy": accuracy,
        "report": report,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
