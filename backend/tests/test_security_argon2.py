"""Unit tests for Argon2id credential hashing and verification utilities."""

import pytest

from backend.app.security.auth import Argon2Authenticator, CredentialValidationError
from backend.app.security.config import SecuritySettings


def _fast_test_settings() -> SecuritySettings:
    # Lower memory cost slightly within allowed test range while preserving Argon2id semantics
    return SecuritySettings(argon2_time_cost=2, argon2_memory_cost_kib=16384, argon2_parallelism=1)


def test_argon2id_hash_and_verify_roundtrip() -> None:
    auth = Argon2Authenticator(_fast_test_settings())
    sample_input = "ephemeral-test-vector-do-not-reuse"
    digest = auth.hash_credential(sample_input)

    assert digest.startswith("$argon2id$")
    assert sample_input not in digest
    assert auth.verify_credential(digest, sample_input) is True
    assert auth.verify_credential(digest, "wrong-candidate") is False
    assert auth.needs_rehash(digest) is False


def test_argon2id_unique_salts_and_rehash_detection() -> None:
    auth_a = Argon2Authenticator(_fast_test_settings())
    auth_b = Argon2Authenticator(
        SecuritySettings(argon2_time_cost=3, argon2_memory_cost_kib=16384, argon2_parallelism=1)
    )
    digest_1 = auth_a.hash_credential("same-ephemeral-input")
    digest_2 = auth_a.hash_credential("same-ephemeral-input")

    assert digest_1 != digest_2
    assert auth_b.needs_rehash(digest_1) is True


def test_argon2id_rejects_empty_and_invalid_hashes() -> None:
    auth = Argon2Authenticator(_fast_test_settings())

    with pytest.raises(CredentialValidationError):
        auth.hash_credential("   ")

    with pytest.raises(CredentialValidationError):
        auth.verify_credential("$bcrypt$invalid", "candidate")

    digest = auth.hash_credential("valid-candidate")
    assert auth.verify_credential(digest, "") is False
