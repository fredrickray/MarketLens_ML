from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class RecommendationAction(str, Enum):
    BUY = "buy"
    HOLD = "hold"
    AVOID = "avoid"


class TimeHorizon(str, Enum):
    SHORT = "short"
    MEDIUM = "medium"
    LONG = "long"


RiskTolerance = Literal["low", "medium", "high"]


class PredictMarketData(BaseModel):
    prices: list[float] = Field(..., min_length=1)
    volume: list[float] = Field(..., min_length=1)
    timestamps: list[str] | None = None

    @model_validator(mode="after")
    def volume_length_matches_prices(self) -> "PredictMarketData":
        if len(self.volume) != len(self.prices):
            msg = "volume length must match prices length"
            raise ValueError(msg)
        return self


class PredictContext(BaseModel):
    time_horizon: TimeHorizon | None = None
    risk_tolerance: RiskTolerance | None = None


class PredictRequest(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=16, pattern=r"^[A-Za-z0-9.\-^]+$")
    market_data: PredictMarketData
    context: PredictContext | None = None


class PredictResponse(BaseModel):
    symbol: str
    action: RecommendationAction
    confidence: float = Field(..., ge=0.0, le=1.0)
    explanation: str
    model_version: str | None = None
    features_used: list[str] | None = None
