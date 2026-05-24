from fastapi import APIRouter, Depends

from app.api.deps import verify_api_key
from app.config import Settings, get_settings
from app.schemas.predict import PredictRequest, PredictResponse
from app.services.predictor import PredictorService

router = APIRouter(tags=["predict"])


def get_predictor(settings: Settings = Depends(get_settings)) -> PredictorService:
    return PredictorService(settings)


@router.post(
    "/predict",
    response_model=PredictResponse,
    dependencies=[Depends(verify_api_key)],
)
def predict(
    payload: PredictRequest,
    predictor: PredictorService = Depends(get_predictor),
) -> PredictResponse:
    return predictor.predict(payload)
