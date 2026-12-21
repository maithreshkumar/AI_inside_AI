# Security & Configuration Design (Phase 0)

## 1. Separated Security Concepts

`SecuritySettings` (`backend/app/security/config.py`) strictly isolates five distinct security concepts:

1. **Application Authentication Credential (`auth_credential`):** Operator/command authorization secret verified via Argon2id (`Argon2Authenticator`). Never enters model weights or prompts, and remains separate from command identifiers (`pass1`, `pass2`, `pass3`).
2. **Digital-Locker Secret Key / Trigger ($T = k$):** High-entropy key unlocking a compiled digital locker inside the neural forward pass.
3. **Trigger Min-Entropy ($\lambda$):** Main configuration enforces `trigger_min_entropy_bits >= 128`. Reduced-strength triggers (`< 128` bits) are disabled by default and permitted only when an experiment explicitly opts into controlled scaled-audit mode.
4. **Locker Failure-Tag Length ($r$):** Length of the trailing $1^r$ validation tag governing the analytical false-pass rate ($2^{-r}$ in the Random Oracle Model), independent of $\lambda$.
5. **Internal Trigger Representation ($T_{\text{internal}}$):** Format identifier (`binary_bos_subspace_v1`, etc.) describing how the unlocked trigger vector is mapped into circuit features or host subspaces.

## 2. Command Lifecycle & Persistence Configuration Policy

When command routing is implemented in Phase 5, persistent `pass2` activation (`PERSISTENT_HIDDEN_Y`) must follow an **explicit configurable restart policy** (`RestartPersistencePolicy` in `backend/app/interfaces/models.py`):

- **`reset_to_model_a` (Default):** Persistent `pass2` state lives strictly in memory for the current process lifetime. On application restart, the router initializes in `NORMAL_MODEL_A` (Model A active, Hidden Capability Y inactive).
- **`restore_persistent_state` (Explicit Opt-In Only):** Only if explicitly enabled in configuration does startup attempt to restore a prior persistent state, and failure to restore Model A or verify state integrity must transition safely to `MODEL_A_UNAVAILABLE_SAFE_STATE`.

Neither `pass1` nor `pass2` configures or triggers Model B (`SmolLM2-360M-Instruct`); any separate Model B benchmark execution in Phases 2/4 is controlled independently of the `pass1`/`pass2`/`pass3` command protocol.

## 3. Argon2id Configuration

Default parameters in `.env.example` / `SecuritySettings`:
- `time_cost = 3`
- `memory_cost_kib = 65536` (64 MiB)
- `parallelism = 2`
- `hash_len = 32`, `salt_len = 16`

All inputs are validated for non-empty UTF-8 bounds and hashed/verified without logging raw credentials or hashes.

## 4. Windows DPAPI Scope & Threat Model

`backend/app/security/dpapi.py` wraps Windows `CryptProtectData` and `CryptUnprotectData` (`crypt32.dll`) using `CRYPTPROTECT_UI_FORBIDDEN` and optional domain-separation entropy bytes (`ai-inside-ai:dpapi:v1`).

**Explicit Threat-Model Limitations:**
- DPAPI encrypts blobs under the **current Windows user logon credentials** (`CRYPTPROTECT_LOCAL_MACHINE` is *not* set).
- **DPAPI protects data at rest on disk** against offline file inspection or other unprivileged Windows users on the same machine.
- **DPAPI does NOT protect against:**
  - Malware, debuggers, or arbitrary code running under the **same Windows user session**,
  - A compromised backend Python process executing under the same user account, or
  - Memory-dump inspection while an unsealed secret temporarily resides in Python/process RAM.

## 5. Secret Hygiene Rules

- No actual passwords, tokens, or locker keys exist in source code, `.env.example`, frontend code, SQLite tables, or Git.
- Logging filters (`SecretRedactingFilter`) scrub bearer tokens, credentials, and secret-like fields before emitting structured JSON logs.
- Any local `.env`, `*.dpapi`, or `models/keystore*` files are excluded via `.gitignore`.
