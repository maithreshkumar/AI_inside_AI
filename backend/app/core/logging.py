"""Structured JSON logging with mandatory secret and credential redaction."""

import json
import logging
import re
from datetime import datetime, timezone
from typing import Any

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(secret|password|passwd|credential|token|locker_key|trigger|dpapi|hash|api_key)",
    re.IGNORECASE,
)
_INLINE_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
    re.compile(r"\$argon2(?:id|i|d)\$[^\s\"']+"),
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
]
_RUNTIME_SECRET_LITERALS: set[str] = set()


def register_runtime_secret(secret: str | None) -> None:
    """Register an active secret literal so JSON logs always scrub it cleanly."""
    if secret and len(secret.strip()) >= 4:
        _RUNTIME_SECRET_LITERALS.add(secret)


def redact_value(key: str | None, value: Any) -> Any:
    """Redact sensitive values recursively by key name or inline token patterns."""
    if key and _SENSITIVE_KEY_PATTERN.search(key):
        return "[REDACTED]"
    if isinstance(value, dict):
        return {k: redact_value(str(k), v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(None, item) for item in value]
    if isinstance(value, str):
        sanitized = value
        for lit in tuple(_RUNTIME_SECRET_LITERALS):
            if lit in sanitized:
                sanitized = sanitized.replace(lit, "[REDACTED]")
        for pattern in _INLINE_SECRET_PATTERNS:
            sanitized = pattern.sub(lambda m: f"{m.group(1)}[REDACTED]" if m.lastindex else "[REDACTED]", sanitized)
        return sanitized
    return value


class SecretRedactingFilter(logging.Filter):
    """Filter log records to scrub credential patterns before formatting."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_value(None, record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: redact_value(str(k), v) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_value(None, arg) for arg in record.args)
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as compact single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload["fields"] = redact_value(None, extra)
        if record.exc_info:
            payload["exception"] = redact_value(None, self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure root structured logger once without exposing sensitive data."""
    logger = logging.getLogger("ai_inside_ai")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    handler = logging.StreamHandler()
    handler.addFilter(SecretRedactingFilter())
    handler.setFormatter(StructuredJsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger
