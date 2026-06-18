from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.features.spec import FEATURE_NAMES, FEATURE_SET_VERSION
from app.schemas.predict import RecommendationAction
from app.training.dataset import label_to_int


@dataclass(frozen=True)
class TrainMetrics:
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]


@dataclass(frozen=True)
class TrainResult:
    artifact_dir: Path
    model_version: str
    metrics: TrainMetrics
    train_rows: int
    test_rows: int


def _int_to_label(value: int) -> RecommendationAction:
    order = list(RecommendationAction)
    return order[value]


def train_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    artifact_dir: Path,
    model_version: str = "v1",
    random_state: int = 42,
) -> TrainResult:
    if train_df.empty or test_df.empty:
        msg = "Training and test datasets must not be empty"
        raise ValueError(msg)

    x_train = train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_train = train_df["label"].map(label_to_int).to_numpy(dtype=np.int64)
    x_test = test_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y_test = test_df["label"].map(label_to_int).to_numpy(dtype=np.int64)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=8,
                    min_samples_leaf=4,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train, y_train)
    model = pipeline.named_steps["model"]
    class_order = [_int_to_label(int(value)).value for value in model.classes_]
    predictions = pipeline.predict(x_test)
    accuracy = float(accuracy_score(y_test, predictions))
    report = classification_report(
        y_test,
        predictions,
        target_names=[a.value for a in RecommendationAction],
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = float(report["macro avg"]["f1-score"])
    per_class = {
        key: {
            "precision": float(value["precision"]),
            "recall": float(value["recall"]),
            "f1": float(value["f1-score"]),
        }
        for key, value in report.items()
        if key in [a.value for a in RecommendationAction]
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_dir / "model.joblib")

    metadata = {
        "model_version": model_version,
        "feature_set_version": FEATURE_SET_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "classes": class_order,
        "trained_at": datetime.now(UTC).isoformat(),
        "algorithm": "RandomForestClassifier",
        "train_rows": len(train_df),
        "test_rows": len(test_df),
    }
    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }
    (artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    return TrainResult(
        artifact_dir=artifact_dir,
        model_version=model_version,
        metrics=TrainMetrics(
            accuracy=accuracy,
            macro_f1=macro_f1,
            per_class=per_class,
        ),
        train_rows=len(train_df),
        test_rows=len(test_df),
    )


def metrics_as_dict(metrics: TrainMetrics) -> dict[str, object]:
    return asdict(metrics)
