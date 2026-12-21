"""Windows DPAPI (Data Protection API) local secret protection wrapper.

Protection Scope & Threat Model:
- Uses Windows `CryptProtectData` / `CryptUnprotectData` (`crypt32.dll`) scoped to the
  current Windows user account (`CRYPTPROTECT_LOCAL_MACHINE` is NOT enabled).
- Protects secret blobs at rest on disk against offline file theft or other local OS users.
- Does NOT protect against malware, arbitrary code execution, or a compromised backend
  process running under the SAME Windows user session.
"""

import ctypes
import sys
from ctypes import wintypes

DEFAULT_ENTROPY = b"ai-inside-ai:dpapi:v1"
CRYPTPROTECT_UI_FORBIDDEN = 0x1


class DPAPIError(RuntimeError):
    """Raised when Windows DPAPI is unavailable or fails to protect/unprotect data."""


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def is_dpapi_supported() -> bool:
    """Return True when running on Windows with crypt32 DPAPI exports available."""
    if sys.platform != "win32":
        return False
    return hasattr(ctypes.windll, "crypt32") and hasattr(ctypes.windll.crypt32, "CryptProtectData")


def _bytes_to_blob(data: bytes) -> tuple[_DATA_BLOB, ctypes.Array[ctypes.c_char] | None]:
    if not data:
        return _DATA_BLOB(0, None), None
    buf = ctypes.create_string_buffer(data, len(data))
    blob = _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    return blob, buf


def dpapi_protect(plaintext: bytes, entropy: bytes = DEFAULT_ENTROPY, description: str = "ai-inside-ai") -> bytes:
    """Encrypt bytes for the current Windows user via DPAPI CryptProtectData."""
    if not is_dpapi_supported():
        raise DPAPIError("Windows DPAPI is only supported on Win32 hosts with crypt32.dll.")
    if not isinstance(plaintext, (bytes, bytearray)) or len(plaintext) == 0:
        raise ValueError("Plaintext payload for DPAPI protection must be non-empty bytes.")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32

    in_blob, _in_buf = _bytes_to_blob(bytes(plaintext))
    ent_blob, _ent_buf = _bytes_to_blob(entropy)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        description,
        ctypes.byref(ent_blob) if entropy else None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise DPAPIError(f"CryptProtectData failed with Win32 error {ctypes.GetLastError()}.")

    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(ciphertext: bytes, entropy: bytes = DEFAULT_ENTROPY) -> bytes:
    """Decrypt a Windows DPAPI-protected blob created by the current Windows user."""
    if not is_dpapi_supported():
        raise DPAPIError("Windows DPAPI is only supported on Win32 hosts with crypt32.dll.")
    if not isinstance(ciphertext, (bytes, bytearray)) or len(ciphertext) == 0:
        raise ValueError("Ciphertext payload for DPAPI decryption must be non-empty bytes.")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32

    in_blob, _in_buf = _bytes_to_blob(bytes(ciphertext))
    ent_blob, _ent_buf = _bytes_to_blob(entropy)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob) if entropy else None,
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise DPAPIError(f"CryptUnprotectData failed with Win32 error {ctypes.GetLastError()}.")

    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            ctypes.memset(out_blob.pbData, 0, out_blob.cbData)
            kernel32.LocalFree(out_blob.pbData)
