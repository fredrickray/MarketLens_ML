# MarketLens ML Service

FastAPI inference service for [MarketLens API](../MarketLens_API). Implements the contract expected by the NestJS `MlClient` (`POST /predict`, `GET /health`).

## Project layout

```
MarketLens_ML/
├── app/
│   ├── main.py              # FastAPI app factory
│   ├── config.py            # Env settings
│   ├── api/routes/          # HTTP routes
│   ├── schemas/             # Request/response models (Nest contract)
│   └── services/            # Predictor (stub today → real model later)
├── models/artifacts/        # Saved models (future phases)
├── data/raw/                # Training data (future phases)
├── tests/
├── requirements.txt
└── .env.example
```

## Quick start

```bash
cd ~/Documents/MarketLens_ML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Health: http://localhost:8000/health  
- Docs: http://localhost:8000/docs  
- Predict: `POST http://localhost:8000/predict`

## Connect NestJS API

In `MarketLens_API/.env`:

```env
ML_SERVICE_URL=http://localhost:8000
ML_SERVICE_MOCK=false
ML_PREDICT_PATH=/predict
# Optional shared secret (must match ML_API_KEY in this service)
# ML_SERVICE_API_KEY=your-secret
```

Restart the Nest API. Analysis calls will hit this service instead of the built-in mock.

## API contract

### `GET /health`

```json
{
  "status": "ok",
  "service": "marketlens-ml",
  "environment": "development",
  "model_version": "stub-v0"
}
```

### `POST /predict`

**Headers:** `Content-Type: application/json`  
Optional: `X-API-Key` (required when `ML_API_KEY` is set in this service)

**Body:**

```json
{
  "symbol": "AAPL",
  "market_data": {
    "prices": [195, 198, 200],
    "volume": [1000000, 1100000, 1200000],
    "timestamps": ["2026-01-01T00:00:00Z"]
  },
  "context": {
    "time_horizon": "medium",
    "risk_tolerance": "medium"
  }
}
```

**Response:**

```json
{
  "symbol": "AAPL",
  "action": "hold",
  "confidence": 0.72,
  "explanation": "...",
  "model_version": "stub-v0",
  "features_used": ["price_delta_pct"]
}
```

`action` is one of: `buy`, `hold`, `avoid`.

## Tests

```bash
pytest
```

## Planned ML phases

1. Feature engineering pipeline  
2. Training scripts + artifact versioning  
3. Real model inference in `PredictorService`  
4. Explainability endpoints (optional)

The current `PredictorService` is a **stub** aligned with the Nest mock so you can integrate end-to-end before training.
