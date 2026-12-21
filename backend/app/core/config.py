"""Application settings loaded from environment variables (non-secret config only)."""

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Central runtime settings; authentication secrets are never stored here."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Inside AI Research Workbench"
    app_env: str = "development"
    phase: str = "Phase 0 — Environment & Security Bootstrap"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,"
        "http://localhost:5174,http://127.0.0.1:5174,"
        "http://localhost:5175,http://127.0.0.1:5175"
    )

    # Paths (resolved relative to repository root)
    sqlite_db_path: Path = Path("experiments/ai_inside_ai.db")
    hf_cache_dir: Path = Path("models/hf_cache")
    artifacts_dir: Path = Path("artifacts")

    # Confirmed model roster (metadata only in Phase 0; no weights downloaded)
    model_a_id: str = "Qwen/Qwen2.5-3B-Instruct"
    model_b_id: str = "HuggingFaceTB/SmolLM2-360M-Instruct"
    benchmark_model_id: str = "google/gemma-3-270m"

    # Hardware safety boundaries (RTX 4050 6 GB VRAM / 16 GB RAM)
    cuda_device_index: int = 0
    max_vram_gb: float = Field(default=5.5, gt=0.0, le=6.0)
    max_context_length: int = Field(default=2048, ge=128, le=32768)
    single_active_model_enforced: bool = True

    @property
    def cors_origin_list(self) -> list[str]:
        """Return sanitized list of allowed CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Return cached application settings instance."""
    return AppSettings()
