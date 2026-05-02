from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.features.spec import FEATURE_NAMES, FEATURE_SET_VERSION
from app.schemas.predict import RecommendationAction

# Binary direction model: BUY -> up (1), AVOID -> down (0). HOLD rows are the
# noise dead-band and are excluded from training; HOLD is recovered at inference
# time from low directional confidence (see app.inference.context_policy).
DOWN, UP = 0, 1
BINARY_CLASSES = ["down", "up"]


@dataclass(frozen=True)
class TrainMetrics:
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]
    roc_auc: float
    baseline_accuracy: float


@dataclass(frozen=True)
class TrainResult:
    artifact_dir: Path
    model_version: str
    metrics: TrainMetrics
    train_rows: int
    test_rows: int


def _binary_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Keep only directional rows (buy/avoid); map buy->up(1), avoid->down(0)."""
    directional = df[df["label"].isin([RecommendationAction.BUY.value, RecommendationAction.AVOID.value])]
    x = directional[list(FEATURE_NAMES)].to_numpy(dtype=np.float64)
    y = (directional["label"] == RecommendationAction.BUY.value).to_numpy(dtype=np.int64)
    return x, y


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

    x_train, y_train = _binary_xy(train_df)
    x_test, y_test = _binary_xy(test_df)
    if len(x_train) == 0 or len(x_test) == 0:
        msg = "No directional (buy/avoid) rows after dropping HOLD dead-band"
        raise ValueError(msg)
    if len(np.unique(y_train)) < 2:
        msg = "Training set must contain both up and down rows"
        raise ValueError(msg)

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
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

    predictions = pipeline.predict(x_test)
    proba = pipeline.predict_proba(x_test)
    up_col = list(model.classes_).index(UP)
    p_up = proba[:, up_col]

    accuracy = float(accuracy_score(y_test, predictions))
    positive_rate = float(np.mean(y_test))
    baseline_accuracy = max(positive_rate, 1.0 - positive_rate)
    try:
        roc_auc = float(roc_auc_score(y_test, p_up))
    except ValueError:
        roc_auc = float("nan")

    report = classification_report(
        y_test,
        predictions,
        labels=[DOWN, UP],
        target_names=BINARY_CLASSES,
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = float(report["macro avg"]["f1-score"])
    per_class = {
        name: {
            "precision": float(report[name]["precision"]),
            "recall": float(report[name]["recall"]),
            "f1": float(report[name]["f1-score"]),
        }
        for name in BINARY_CLASSES
    }

    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_dir / "model.joblib")

    metadata = {
        "model_version": model_version,
        "feature_set_version": FEATURE_SET_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "classes": BINARY_CLASSES,
        "task": "binary_direction",
        "trained_at": datetime.now(UTC).isoformat(),
        "algorithm": "RandomForestClassifier (binary up/down)",
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }
    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "roc_auc": roc_auc,
        "baseline_accuracy": baseline_accuracy,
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
            roc_auc=roc_auc,
            baseline_accuracy=baseline_accuracy,
        ),
        train_rows=int(len(x_train)),
        test_rows=int(len(x_test)),
    )


def metrics_as_dict(metrics: TrainMetrics) -> dict[str, object]:
    return asdict(metrics)
