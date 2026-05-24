from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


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
    ml_model_version: str = "stub-v0"

    @property
    def api_key_required(self) -> bool:
        return len(self.ml_api_key.strip()) > 0


@lru_cache
def get_settings() -> Settings:
    return Settings()
