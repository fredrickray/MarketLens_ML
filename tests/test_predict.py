import numpy as np

from app.config import get_settings
from app.features.spec import MIN_HISTORY_BARS


def _market_payload():
    prices = list(np.linspace(95, 120, MIN_HISTORY_BARS + 5))
    volume = [1_000_000 + i * 10_000 for i in range(len(prices))]
    return {
        "symbol": "AAPL",
        "market_data": {"prices": prices, "volume": volume},
        "context": {"time_horizon": "medium", "risk_tolerance": "medium"},
    }


def test_predict_returns_contract_shape(client):
    response = client.post("/predict", json=_market_payload())
    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "AAPL"
    assert body["action"] in ("buy", "hold", "avoid")
    assert 0 <= body["confidence"] <= 1
    assert isinstance(body["explanation"], str)
    assert body["model_version"] == "test-v1"
    assert len(body["features_used"]) >= 1


def test_predict_rejects_mismatched_volume(client):
    response = client.post(
        "/predict",
        json={
            "symbol": "AAPL",
            "market_data": {
                "prices": [100.0, 101.0, 102.0],
                "volume": [1_000_000],
            },
        },
    )
    assert response.status_code == 422


def test_predict_rejects_insufficient_history(client):
    response = client.post(
        "/predict",
        json={
            "symbol": "AAPL",
            "market_data": {
                "prices": [100.0, 101.0, 102.0, 103.0],
                "volume": [1, 1, 1, 1],
            },
        },
    )
    assert response.status_code == 422


def test_health_reports_model_loaded(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["model_loaded"] is True
    assert body["feature_set_version"] == get_settings().ml_feature_set_version
