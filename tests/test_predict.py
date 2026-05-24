def test_predict_returns_contract_shape(client):
    response = client.post(
        "/predict",
        json={
            "symbol": "AAPL",
            "market_data": {
                "prices": [100.0, 101.0, 103.0],
                "volume": [1_000_000, 1_100_000, 1_200_000],
            },
            "context": {
                "time_horizon": "medium",
                "risk_tolerance": "medium",
            },
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["symbol"] == "AAPL"
    assert body["action"] in ("buy", "hold", "avoid")
    assert 0 <= body["confidence"] <= 1
    assert isinstance(body["explanation"], str)
    assert body["model_version"]


def test_predict_rejects_mismatched_volume(client):
    response = client.post(
        "/predict",
        json={
            "symbol": "AAPL",
            "market_data": {
                "prices": [100.0, 101.0],
                "volume": [1_000_000],
            },
        },
    )
    assert response.status_code == 422
