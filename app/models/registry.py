from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from app.features.spec import FEATURE_NAMES


@dataclass(frozen=True)
class ModelMetadata:
    model_version: str
    feature_set_version: str
    feature_names: list[str]
    classes: list[str]
    trained_at: str
    algorithm: str
    train_rows: int
    test_rows: int

    @classmethod
    def from_json(cls, payload: dict[str, object]) -> ModelMetadata:
        return cls(
            model_version=str(payload["model_version"]),
            feature_set_version=str(payload["feature_set_version"]),
            feature_names=[str(x) for x in payload["feature_names"]],
            classes=[str(x) for x in payload["classes"]],
            trained_at=str(payload["trained_at"]),
            algorithm=str(payload["algorithm"]),
            train_rows=int(payload["train_rows"]),
            test_rows=int(payload["test_rows"]),
        )


@dataclass
class LoadedModel:
    pipeline: Pipeline
    metadata: ModelMetadata
    metrics: dict[str, object]
    artifact_dir: Path

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(features.reshape(1, -1))[0]

    def feature_importances(self) -> np.ndarray:
        model = self.pipeline.named_steps["model"]
        return np.asarray(model.feature_importances_, dtype=np.float64)


class ModelRegistry:
    def __init__(self, artifact_dir: Path) -> None:
        self._artifact_dir = artifact_dir
        self._loaded: LoadedModel | None = None

    @property
    def artifact_dir(self) -> Path:
        return self._artifact_dir

    def is_available(self) -> bool:
        return (self._artifact_dir / "model.joblib").exists()

    def load(self) -> LoadedModel:
        if self._loaded is not None:
            return self._loaded

        model_path = self._artifact_dir / "model.joblib"
        metadata_path = self._artifact_dir / "metadata.json"
        metrics_path = self._artifact_dir / "metrics.json"

        if not model_path.exists():
            msg = f"Model artifact not found at {model_path}"
            raise FileNotFoundError(msg)

        pipeline = joblib.load(model_path)
        metadata = ModelMetadata.from_json(
            json.loads(metadata_path.read_text(encoding="utf-8"))
        )
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        if metadata.feature_names != list(FEATURE_NAMES):
            msg = "Feature names in artifact do not match current feature spec"
            raise ValueError(msg)

        self._loaded = LoadedModel(
            pipeline=pipeline,
            metadata=metadata,
            metrics=metrics,
            artifact_dir=self._artifact_dir,
        )
        return self._loaded

    def try_load(self) -> LoadedModel | None:
        if not self.is_available():
            return None
        return self.load()
