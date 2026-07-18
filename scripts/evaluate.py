#!/usr/bin/env python3
"""Evaluate a trained artifact against held-out data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

from app.config import PROJECT_ROOT
from app.models.registry import ModelRegistry
from app.training.dataset import load_processed
from app.training.trainer import DOWN, UP, _binary_xy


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

    x_test, y_true = _binary_xy(test_df)
    y_pred = model.pipeline.predict(x_test)
    rf = model.pipeline.named_steps["model"]
    p_up = model.pipeline.predict_proba(x_test)[:, list(rf.classes_).index(UP)]

    accuracy = float(accuracy_score(y_true, y_pred))
    positive_rate = float(np.mean(y_true))
    try:
        roc_auc = float(roc_auc_score(y_true, p_up))
    except ValueError:
        roc_auc = float("nan")
    report = classification_report(
        y_true,
        y_pred,
        labels=[DOWN, UP],
        target_names=["down", "up"],
        output_dict=True,
        zero_division=0,
    )

    payload = {
        "artifact_dir": str(args.artifact_dir),
        "model_version": model.metadata.model_version,
        "task": "binary_direction",
        "test_rows": int(len(x_test)),
        "accuracy": accuracy,
        "baseline_accuracy": max(positive_rate, 1.0 - positive_rate),
        "roc_auc": roc_auc,
        "report": report,
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
