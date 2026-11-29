from functools import lru_cache
from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    environment: str = "development"
    database_url: str = "postgresql+psycopg://robustness:robustness@localhost:5432/robustness"

    # Checkpoints are named seed{N}_{ResNet34|ViT-S_16}.pth, as written by robustness.multiseed.
    model_dir: Path = ROOT / "models"
    model_seeds: str = "42"
    # Optional: download missing checkpoints from <model_base_url>/<file> at startup.
    model_base_url: str | None = None
    torch_threads: int = 2

    results_dir: Path = ROOT / "results"
    samples_dir: Path = ROOT / "samples"

    admin_api_key: str | None = None
    max_upload_bytes: int = 2_000_000
    cors_origins: str = ""
    store_predictions: bool = True

    @field_validator("model_seeds")
    @classmethod
    def _seeds(cls, v: str) -> str:
        [int(s) for s in v.split(",") if s.strip()]
        return v

    @property
    def seeds(self) -> list[int]:
        return [int(s) for s in self.model_seeds.split(",") if s.strip()]

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
