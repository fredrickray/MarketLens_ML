from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env.local", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ml_host: str = "0.0.0.0"
    ml_port: int = 8000
    ml_env: str = "development"
    ml_api_key: str = ""
    ml_model_version: str = "v1"
    ml_model_path: str = "models/artifacts/v1"
    ml_feature_set_version: str = "v2"
    ml_use_stub_fallback: bool = True
    # Binary up/down accuracy gate. Random = 0.50, so this means "beats a coin flip".
    ml_min_accuracy_gate: float = 0.50
    # Decision band over P(up) for mapping to buy/hold/avoid at inference time.
    ml_buy_threshold: float = 0.55
    ml_avoid_threshold: float = 0.45

    @property
    def api_key_required(self) -> bool:
        return len(self.ml_api_key.strip()) > 0

    @property
    def artifact_dir(self) -> Path:
        path = Path(self.ml_model_path)
        if not path.is_absolute():
            return PROJECT_ROOT / path
        return path


@lru_cache
def get_settings() -> Settings:
    return Settings()
