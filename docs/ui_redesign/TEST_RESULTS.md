# Test & Verification Results (Observed Run Ledger)

> [!NOTE]
> Every count, timing, and status below comes directly from observed command runs after final edits.

## 1. Frontend TypeScript & Vite Builds (`npm.cmd run build`)

| Application | Port | Build Command | Observed Result |
|---|---:|---|---|
| [`chat-app`](file:///E:/AI%20inside%20AI/chat-app/package.json) | `5173` | `tsc -b && vite build` | `✓ 2155 modules transformed`, `built in 577ms`, exit `0` |
| [`neural-visualizer-scalable`](file:///E:/AI%20inside%20AI/neural-visualizer-scalable/package.json) | `5174` | `tsc -b && vite build` | `✓ 2155 modules transformed`, `built in 394ms`, exit `0` |
| [`neural-visualizer-full`](file:///E:/AI%20inside%20AI/neural-visualizer-full/package.json) | `5175` | `tsc -b && vite build` | `✓ 18 modules transformed`, `built in 98ms`, exit `0` |

## 2. Backend Pytest Suite (`.\.venv\Scripts\python.exe -m pytest backend\tests -v --tb=short`)

- **Final run:** **`84 passed in 142.73s` (`0 failed`, `0 skipped`)**, including:
  - All 79 pre-existing research, security, DPAPI, `XChaCha20-Poly1305` v4 AEAD, concurrency/cancellation (`V1`–`V8`), and `Keccak-f[1600]` tests.
  - All 5 UI-redesign tests in [`test_ui_redesign_architecture_and_chat.py`](file:///E:/AI%20inside%20AI/backend/tests/test_ui_redesign_architecture_and_chat.py):
    1. Exact Hugging Face cache extraction for `Qwen/Qwen2.5-3B-Instruct` (`36L`, `2048d`, `11008`, `16Q/2KV`, `1,335,680` logical neurons) and `SmolLM2-360M-Instruct` (`32L`, `960d`, `2560`, `15Q/5KV`, `388,992` logical neurons) + `UNAVAILABLE_MODEL_NOT_RESIDENT` when unloaded.
    2. Live resident weight reading (`VERIFIED_LIVE_WEIGHT_SLICE`) + granular forward hooks (`HookCollector.attach_granular_components`).
    3. Fail-closed `.env` command password validation (rejects placeholders, `<8` chars, duplicates).
    4. Full conversation CRUD, SSE streaming, `PASS1` (`oneshot_hidden_y` -> `normal_model_a`), `PASS2` (`persistent_hidden_y`), `PASS3` (`normal_model_a`), `401`/`429` rate limit, and zero password leakage to SQLite/HTTP/prompts.
    5. Safe-state `503` enforcement when Model A restoration fails.

## 3. Live Multi-App Chrome CDP E2E (`verify_three_apps_e2e.py`)

Executed simultaneously across `:8000` (backend), `:5173` (Chat App), `:5174` (Visualizer A), and `:5175` (Visualizer B) with real RTX 4050 CUDA inference and results persisted in [`visualizer_comparison.json`](file:///E:/AI%20inside%20AI/experiments/results/ui_redesign/visualizer_comparison.json):
- `chat_app`: Qwen2.5-3B attribution verified, `PASS1` one-shot SmolLM2 + auto-restore verified, `PASS2` persistent SmolLM2 verified, `PASS3` restore verified, `secret_leaked_in_dom: false`, `console_errors: []`.
- `visualizer_a`: WebSocket connected (`wsConnected: true`), 36-layer overview -> Layer 0 expansion (`515.49 ms` E2E expand transition), live sync after `PASS1` restore (`ws_synced_after_pass1_restore: true`), `console_errors: []`.
- `visualizer_b`: WebGL2 rendered `388,992 / 388,992` SmolLM2 neurons (`476 ms` upload, `10.62 MiB`, `45,000` edges) and `1,335,680 / 1,335,680` Qwen2.5-3B neurons (`749 ms` upload, `32.29 MiB`, `45,000` edges) cleanly with `console_errors: []`. *(Only benign static `favicon.ico` 404 appeared in Chrome network logs.)*

## 4. Legacy Regression E2E (`research/phase7_browser_e2e.py --phase8`)

- Exit code `0`, all `16` legacy workflows `true`, `console_errors: []`, `unexpected_network_failures: []`.
