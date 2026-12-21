"""Unit tests for Windows DPAPI local secret protection and ProtectedKeystore."""

import sys
from pathlib import Path

import pytest

from backend.app.security.dpapi import DPAPIError, dpapi_protect, dpapi_unprotect, is_dpapi_supported
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI is Win32-only")
def test_dpapi_protect_unprotect_roundtrip() -> None:
    assert is_dpapi_supported() is True
    sample = b"ephemeral-dpapi-test-payload"
    sealed = dpapi_protect(sample)

    assert sealed != sample
    assert sample not in sealed
    recovered = dpapi_unprotect(sealed)
    assert recovered == sample


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI is Win32-only")
def test_dpapi_entropy_mismatch_and_tamper_rejected() -> None:
    sealed = bytearray(dpapi_protect(b"bound-payload", entropy=b"domain-a"))

    with pytest.raises(DPAPIError):
        dpapi_unprotect(bytes(sealed), entropy=b"domain-b")

    sealed[-1] ^= 0xFF
    with pytest.raises(DPAPIError):
        dpapi_unprotect(bytes(sealed), entropy=b"domain-a")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI is Win32-only")
def test_protected_keystore_stores_no_plaintext_json(tmp_path: Path) -> None:
    path = tmp_path / "keystore.dpapi"
    store = ProtectedKeystore(path)
    record = KeystoreRecord(
        auth_hashes={"research_mode": "$argon2id$placeholder-for-structure-test"},
        trigger_key_hex="00" * 16,
        trigger_min_entropy_bits=128,
        locker_failure_tag_bits=64,
    )
    store.save(record)

    raw_bytes = path.read_bytes()
    assert b"0000000000000000" not in raw_bytes
    assert b"auth_hashes" not in raw_bytes

    loaded = store.load()
    assert loaded == record
    sanitized = loaded.to_sanitized_metadata()
    assert "auth_hashes" not in sanitized
    assert "trigger_key_hex" not in sanitized
    assert sanitized["trigger_min_entropy_bits"] == 128
