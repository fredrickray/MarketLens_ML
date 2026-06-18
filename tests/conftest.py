import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import create_app
from app.training.dataset import build_synthetic_dataset, time_split
from app.training.trainer import train_baseline


def _sample_prices(length: int = 30, start: float = 100.0) -> list[float]:
    prices = [start]
    for i in range(1, length):
        prices.append(prices[-1] * (1 + 0.002 * ((-1) ** i)))
    return prices


@pytest.fixture
def trained_artifact(tmp_path, monkeypatch: pytest.MonkeyPatch):
    df = build_synthetic_dataset(symbols=["AAPL", "MSFT", "GOOGL"])
    train_df, test_df = time_split(df, test_ratio=0.25)
    artifact_dir = tmp_path / "v1"
    train_baseline(train_df, test_df, artifact_dir=artifact_dir, model_version="test-v1")

    monkeypatch.setenv("ML_MODEL_PATH", str(artifact_dir))
    monkeypatch.setenv("ML_USE_STUB_FALLBACK", "false")
    monkeypatch.setenv("ML_API_KEY", "")
    get_settings.cache_clear()
    yield artifact_dir
    get_settings.cache_clear()


@pytest.fixture
def client(trained_artifact, monkeypatch: pytest.MonkeyPatch):
    _ = trained_artifact
    get_settings.cache_clear()
    application = create_app()
    with TestClient(application) as test_client:
        yield test_client
    get_settings.cache_clear()
