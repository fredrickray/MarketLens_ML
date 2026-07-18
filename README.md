# MarketLens ML Service

FastAPI inference service for [MarketLens API](../MarketLens_API). Trained baseline model with feature engineering, labeling, context-aware inference, and explainability.

## Project layout

```
MarketLens_ML/
├── app/
│   ├── features/          # Phase 1 — feature contract + builder
│   ├── labels/            # Phase 2 — forward-return labeling
│   ├── training/          # Phase 2–3 — dataset + trainer
│   ├── models/            # Phase 3/6 — artifact registry
│   ├── inference/         # Phase 4–5 — context policy + explainer
│   ├── services/          # Predictor orchestration
│   └── api/routes/        # /health, /predict
├── data/processed/        # Parquet datasets
├── models/artifacts/v1/   # model.joblib, metadata.json, metrics.json
├── scripts/               # build_dataset, train, evaluate
└── tests/
```

## Quick start

```bash
cd ~/Documents/MarketLens_ML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Build data + train v1 artifact
python scripts/build_dataset.py
python scripts/train.py

uvicorn app.main:app --reload --port 8000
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
```

Restart the Nest API.

## Feature contract (v2)

Requires **≥ 21** price/volume bars. Features:

`return_1d`, `return_5d`, `return_10d`, `return_20d`, `volatility_20d`, `volume_ratio_5d`, `price_vs_sma_20`, `rsi_14`, `sma_5_vs_sma_20`, `vol_ratio_5_20`, `volume_trend_5_20`

## Training pipeline

```bash
# Synthetic data (default) or yfinance when available
python scripts/build_dataset.py --source auto

# Train RandomForest baseline
python scripts/train.py --rebuild-data

# Evaluate held-out test split
python scripts/evaluate.py
```

Artifacts written to `models/artifacts/v1/`:

- `model.joblib` — sklearn pipeline (scaler + RandomForest)
- `metadata.json` — version, features, classes, trained_at
- `metrics.json` — accuracy, macro F1, per-class scores

## Inference behavior

1. Build features from Nest `market_data`
2. Model `predict_proba`
3. **Context policy** adjusts probabilities using `time_horizon` + `risk_tolerance`
4. **Explainer** returns top feature drivers in `explanation` and `features_used`

If no artifact is loaded and `ML_USE_STUB_FALLBACK=true`, a simple stub is used.

## Docker

```bash
docker build -t marketlens-ml .
docker run -p 8000:8000 marketlens-ml
```

Train artifacts locally before building the image (Dockerfile copies `models/` and `data/processed/`).

## Tests

```bash
pytest
```

## Environment

| Variable | Default | Description |
|----------|---------|-------------|
| `ML_MODEL_PATH` | `models/artifacts/v1` | Artifact directory |
| `ML_USE_STUB_FALLBACK` | `true` | Use stub when model missing |
| `ML_MIN_ACCURACY_GATE` | `0.45` | Fail `scripts/train.py` if below |
| `ML_API_KEY` | empty | Optional `X-API-Key` auth |
