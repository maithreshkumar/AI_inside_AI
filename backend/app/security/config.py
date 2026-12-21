"""Separated security configuration keeping credentials, keys, and tags distinct."""

from pathlib import Path
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SecuritySettings(BaseSettings):
    """Security configuration separating app authentication from digital-locker contracts.

    Distinctions enforced here:
    1. Application authentication credential (Argon2id verified; never neural trigger).
    2. Digital-locker secret key / trigger (min-entropy >= 128 bits in main config).
    3. Locker failure-tag length r (bounds random-oracle tag false-pass 2^-r).
    4. Internal trigger representation (circuit input encoding format identifier).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # 1. Application authentication (Argon2id)
    argon2_time_cost: int = Field(default=3, ge=1, le=20)
    argon2_memory_cost_kib: int = Field(default=65536, ge=8192, le=1048576)
    argon2_parallelism: int = Field(default=2, ge=1, le=16)
    argon2_hash_len: int = Field(default=32, ge=16, le=64)
    argon2_salt_len: int = Field(default=16, ge=16, le=32)
    auth_max_failures_per_window: int = Field(default=5, ge=1, le=50)
    auth_window_seconds: int = Field(default=60, ge=10, le=3600)

    # 2. Digital-locker secret key / trigger parameters (NO actual keys stored here)
    trigger_min_entropy_bits: int = Field(default=128, ge=16, le=512)
    trigger_key_bits: int = Field(default=128, ge=16, le=512)
    allow_experimental_reduced_strength_trigger: bool = False

    # 3. Locker failure-tag length r (separate from trigger min-entropy / key length)
    locker_failure_tag_bits: int = Field(default=64, ge=16, le=256)

    # 4. Internal circuit-facing trigger encoding format identifier
    internal_trigger_encoding: str = "binary_bos_subspace_v1"

    # 5. Windows DPAPI-sealed keystore destination (does not exist until configured)
    keystore_dpapi_path: Path = Path("models/keystore.dpapi")

    @model_validator(mode="after")
    def validate_cryptographic_bounds(self) -> "SecuritySettings":
        """Enforce >= 128-bit min-entropy unless explicitly flagged for controlled experiments."""
        if not self.allow_experimental_reduced_strength_trigger and self.trigger_min_entropy_bits < 128:
            raise ValueError(
                "Main security configuration requires trigger_min_entropy_bits >= 128. "
                "Reduced-strength triggers require allow_experimental_reduced_strength_trigger=True."
            )
        if self.trigger_key_bits < self.trigger_min_entropy_bits:
            raise ValueError(
                "trigger_key_bits cannot be smaller than trigger_min_entropy_bits."
            )
        return self
