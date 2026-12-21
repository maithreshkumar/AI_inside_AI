"""Tests for separated security contracts, min-entropy bounds, and log redaction."""

import logging

import pytest

from backend.app.core.logging import SecretRedactingFilter, redact_value
from backend.app.security.config import SecuritySettings


def test_security_settings_enforces_128_bit_min_entropy_by_default() -> None:
    cfg = SecuritySettings()
    assert cfg.trigger_min_entropy_bits >= 128
    assert cfg.trigger_key_bits >= cfg.trigger_min_entropy_bits
    assert cfg.locker_failure_tag_bits == 64

    with pytest.raises(ValueError, match="128"):
        SecuritySettings(trigger_min_entropy_bits=64, trigger_key_bits=64)

    exp_cfg = SecuritySettings(
        trigger_min_entropy_bits=16,
        trigger_key_bits=16,
        allow_experimental_reduced_strength_trigger=True,
    )
    assert exp_cfg.trigger_min_entropy_bits == 16


def test_log_redaction_scrubs_secrets_and_argon_hashes() -> None:
    redacted = redact_value(
        None,
        {
            "auth_credential": "secret-should-hide",
            "locker_key": "deadbeef",
            "safe_field": "Qwen/Qwen2.5-3B-Instruct",
            "inline": "token Bearer abcdef12345 and $argon2id$v=19$m=65536,t=3,p=2$salt$hash",
        },
    )
    assert redacted["auth_credential"] == "[REDACTED]"
    assert redacted["locker_key"] == "[REDACTED]"
    assert redacted["safe_field"] == "Qwen/Qwen2.5-3B-Instruct"
    assert "abcdef12345" not in redacted["inline"]
    assert "$argon2id$" not in redacted["inline"]

    filt = SecretRedactingFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Bearer topsecret_token_xyz",
        args=(),
        exc_info=None,
    )
    assert filt.filter(record) is True
    assert "topsecret_token_xyz" not in record.msg
