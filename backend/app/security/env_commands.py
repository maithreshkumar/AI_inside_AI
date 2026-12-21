"""Backend-only environment command password validation (PASS1/PASS2/PASS3)."""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, SecretStr

from backend.app.core.logging import register_runtime_secret
from backend.app.interfaces.models import CommandAction

PLACEHOLDER_PASSWORDS = frozenset({"", "change_this_password", "changeme", "password", "pass1", "pass2", "pass3"})


class CommandPasswordConfigError(RuntimeError):
    """Raised when environment PASS1/PASS2/PASS3 credentials are missing, duplicated, or invalid."""


@dataclass(frozen=True)
class CommandPasswordSet:
    """In-memory hashed verifier for backend-only PASS1/PASS2/PASS3 password authentication."""

    pass1_sha256: str
    pass2_sha256: str
    pass3_sha256: str

    def match(self, candidate: str) -> tuple[CommandAction | None, str]:
        """Constant-time check returning matched CommandAction + non-secret remainder (never logs secret)."""
        stripped = candidate.strip()
        if not stripped:
            return None, ""
        tokens = stripped.split(maxsplit=1)
        head = tokens[0]
        rest = tokens[1] if len(tokens) > 1 else ""

        for raw_check, rem in ((stripped, ""), (head, rest)):
            dig = hashlib.sha256(raw_check.encode("utf-8")).hexdigest()
            if hmac.compare_digest(dig, self.pass1_sha256):
                return CommandAction.PASS1_ACTIVATE_Y_ONESHOT, rem
            if hmac.compare_digest(dig, self.pass2_sha256):
                return CommandAction.PASS2_ACTIVATE_Y_PERSISTENT, rem
            if hmac.compare_digest(dig, self.pass3_sha256):
                return CommandAction.PASS3_DEACTIVATE_Y_RESTORE_A, rem
        return None, candidate


class _RawEnvCommandSettings(BaseModel):
    model_config = ConfigDict(extra="ignore")

    pass1_password: SecretStr | None = None
    pass2_password: SecretStr | None = None
    pass3_password: SecretStr | None = None


def load_env_command_passwords(
    *,
    env_file: Path | None = Path(".env"),
    strict: bool = True,
    override_map: dict[str, str] | None = None,
) -> CommandPasswordSet | None:
    """Load and validate PASS1_PASSWORD, PASS2_PASSWORD, PASS3_PASSWORD exclusively on backend.

    Rejects missing, placeholder, short (<8 chars), or duplicate credentials cleanly (fail closed).
    """
    file_vals: dict[str, Any] = {}
    if env_file is not None and Path(env_file).is_file():
        file_vals = {k: v for k, v in dotenv_values(str(env_file)).items() if v is not None}

    def _pick(key: str) -> str | None:
        if override_map is not None and key in override_map:
            return override_map[key]
        if key in os.environ:
            return os.environ[key]
        val = file_vals.get(key)
        return str(val) if val is not None else None

    raw = _RawEnvCommandSettings(
        pass1_password=SecretStr(p1) if (p1 := _pick("PASS1_PASSWORD")) is not None else None,
        pass2_password=SecretStr(p2) if (p2 := _pick("PASS2_PASSWORD")) is not None else None,
        pass3_password=SecretStr(p3) if (p3 := _pick("PASS3_PASSWORD")) is not None else None,
    )

    vals = [
        ("PASS1_PASSWORD", raw.pass1_password),
        ("PASS2_PASSWORD", raw.pass2_password),
        ("PASS3_PASSWORD", raw.pass3_password),
    ]
    present = [(k, v.get_secret_value()) for k, v in vals if v is not None]
    if len(present) == 0:
        if strict:
            raise CommandPasswordConfigError(
                "Missing PASS1_PASSWORD, PASS2_PASSWORD, and PASS3_PASSWORD in backend configuration."
            )
        return None

    if len(present) != 3:
        missing = [k for k, v in vals if v is None]
        raise CommandPasswordConfigError(
            f"Incomplete command password configuration; missing: {', '.join(missing)}."
        )

    cleaned: list[str] = []
    for name, secret_val in present:
        trimmed = secret_val.strip()
        if trimmed.lower() in PLACEHOLDER_PASSWORDS or len(trimmed) < 8:
            raise CommandPasswordConfigError(
                f"{name} must be non-placeholder and at least 8 characters long."
            )
        register_runtime_secret(trimmed)
        cleaned.append(trimmed)

    if len(set(cleaned)) != 3:
        raise CommandPasswordConfigError(
            "Duplicate command passwords detected; PASS1_PASSWORD, PASS2_PASSWORD, and PASS3_PASSWORD must all be distinct."
        )

    return CommandPasswordSet(
        pass1_sha256=hashlib.sha256(cleaned[0].encode("utf-8")).hexdigest(),
        pass2_sha256=hashlib.sha256(cleaned[1].encode("utf-8")).hexdigest(),
        pass3_sha256=hashlib.sha256(cleaned[2].encode("utf-8")).hexdigest(),
    )
