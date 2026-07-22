from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    models_dir: Path = Path("./models")
    outputs_dir: Path = Path("./outputs")
    configs_dir: Path = Path("./configs")
    default_preset: str = "draft"
    default_quant: str = "Q4_K_M"
    torch_dtype: str = "bfloat16"
    video_maker_mirror: str = "modelscope"
    api_host: str = "127.0.0.1"
    api_port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
