# PASS1 / PASS2 / PASS3 Command Lifecycle & Backend Verification

## 1. Security Invariants

1. **Zero Frontend Knowledge:** The frontend apps (`chat-app/`, `neural-visualizer-scalable/`, `neural-visualizer-full/`) contain zero hardcoded passwords, hashes, or comparisons.
2. **Constant-Time Digest Comparison:** [`CommandPasswordSet.match()`](file:///E:/AI%20inside%20AI/backend/app/security/env_commands.py) computes SHA-256 digests and compares them with `hmac.compare_digest`.
3. **Log & Database Isolation:** Configured command passwords are registered with [`register_runtime_secret()`](file:///E:/AI%20inside%20AI/backend/app/core/logging.py) so structured JSON logs automatically redact them, and [`backend/app/api/conversations.py`](file:///E:/AI%20inside%20AI/backend/app/api/conversations.py) intercepts command submissions before inserting chat messages or calling any model forward pass.

## 2. Mode Transitions

| Command Env Var | Lifecycle Effect | Model Execution Behavior | Auto-Restore Guarantee |
|---|---|---|---|
| `PASS1_PASSWORD` | Enters `oneshot_hidden_y` (arms `_armed_oneshot_hidden_y`) | Unloads Qwen2.5-3B, unseals DPAPI DEK + authenticates `XChaCha20-Poly1305` v4 AEAD + verifies 24-round `Keccak-f[1600]` gate, executes `SmolLM2-360M-Instruct` for one prompt (either inline or next chat turn) | **Always** unloads SmolLM2 & restores `Qwen/Qwen2.5-3B-Instruct` in `finally:` (`normal_model_a`), or enters `MODEL_A_UNAVAILABLE_SAFE_STATE` (`HTTP 503`) if restore fails |
| `PASS2_PASSWORD` | Enters `persistent_hidden_y` | Subsequent chat turns route to `SmolLM2-360M-Instruct` via `HOST_CRYPTO_GATED_SMOLLM2` while recording real provenance | Remains in `persistent_hidden_y` until `PASS3_PASSWORD` or restart |
| `PASS3_PASSWORD` | Restores `normal_model_a` | Unloads Model B (when idle) and reloads `Qwen/Qwen2.5-3B-Instruct` | Fails closed to `MODEL_A_UNAVAILABLE_SAFE_STATE` (`HTTP 503`) if Qwen fails reload |

## 3. Rate Limiting & Failure Handling

- Invalid password attempts submitted to `POST /api/v1/commands/activate` or `is_command_attempt=true` return `HTTP 401` and are tracked in the backend sliding-window rate limiter; repeated failures return `HTTP 429`.
- Blocked research bypass targets (`HOST_ARCH_EXTENDED_SMOLLM2`, `HOST_ARCH_EXTENDED_SMOLLM2_V2`) continue to fail closed with `HTTP 409`.
