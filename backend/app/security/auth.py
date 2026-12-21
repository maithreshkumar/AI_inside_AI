"""Argon2id application credential hashing and verification utilities.

Important: Application credential authentication is strictly separate from the
neural digital-locker primitive evaluated inside compiled forward passes.
"""

from argon2 import PasswordHasher, Type
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from .config import SecuritySettings


class CredentialValidationError(ValueError):
    """Raised when a supplied credential or stored hash fails validation rules."""


class Argon2Authenticator:
    """Configurable Argon2id password hasher and constant-time verifier."""

    def __init__(self, settings: SecuritySettings | None = None):
        self.settings = settings or SecuritySettings()
        self._hasher = PasswordHasher(
            time_cost=self.settings.argon2_time_cost,
            memory_cost=self.settings.argon2_memory_cost_kib,
            parallelism=self.settings.argon2_parallelism,
            hash_len=self.settings.argon2_hash_len,
            salt_len=self.settings.argon2_salt_len,
            type=Type.ID,
        )

    @staticmethod
    def _validate_credential(credential: str) -> str:
        if not isinstance(credential, str) or not credential.strip():
            raise CredentialValidationError("Credential must be a non-empty string.")
        if len(credential) > 512:
            raise CredentialValidationError("Credential exceeds maximum permitted length (512 chars).")
        return credential

    def hash_credential(self, credential: str) -> str:
        """Hash an application credential with a fresh cryptographic salt via Argon2id."""
        valid = self._validate_credential(credential)
        return self._hasher.hash(valid)

    def verify_credential(self, stored_hash: str, candidate: str) -> bool:
        """Verify candidate credential against an Argon2id hash without raising on mismatch."""
        if not isinstance(stored_hash, str) or not stored_hash.startswith("$argon2id$"):
            raise CredentialValidationError("Stored digest must be a valid Argon2id hash.")
        try:
            valid_candidate = self._validate_credential(candidate)
        except CredentialValidationError:
            return False

        try:
            return self._hasher.verify(stored_hash, valid_candidate)
        except VerifyMismatchError:
            return False
        except (VerificationError, InvalidHashError) as exc:
            raise CredentialValidationError("Invalid or corrupted Argon2id hash.") from exc

    def needs_rehash(self, stored_hash: str) -> bool:
        """Return True if stored hash parameters differ from current SecuritySettings."""
        return self._hasher.check_needs_rehash(stored_hash)
