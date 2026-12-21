# Implementation Plan & Affected-Files Matrix

**Phase Scope:** Stages 1–8 (`chat-app` :5173, `neural-visualizer-scalable` :5174, `neural-visualizer-full` :5175, shared backend extensions)  

---

## Stage Breakdown

- **Stage 1 — Repository Audit & Architecture Proposal:** Document current state, gaps, proposed 3-app architecture, affected files, and risks (`ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `TODO.md`).
- **Stage 2 — Backend Architecture Extraction & Live Telemetry:** Implement `backend/app/services/architecture_extractor.py` (`arch_v1`), expand `HookCollector` with fine-grained component instrumentation (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), add bounded `/api/v1/architecture/*` router (`backend/app/api/architecture.py`), and add WS execution stage / transition events (`command_controller.py`, `chat.py` WS).
- **Stage 3 — Chat Backend, Streaming, Persistence & `.env` Passwords:** Add `conversations` & `messages` SQLite tables (`database.py`, `chat_store.py`), add `transformers.TextIteratorStreamer` streaming to `TransformersModelLoader`, implement `.env` `PASS1_PASSWORD`/`PASS2_PASSWORD`/`PASS3_PASSWORD` validator (`env_commands.py`, `.env.example`, local gitignored `.env`, startup validation, log scrubbing), integrate seamless PASS1/2/3 + Model A / gated SmolLM2 attribution (`backend/app/api/conversations.py`, `chat.py`), and scaffold minimal **`chat-app/`** (Vite React + Markdown + code highlighting + copy + streaming + attribution + links to `:5174` & `:5175`).
- **Stage 4 — Neural Visualizer A (`neural-visualizer-scalable/`, Port `5174`):** Build independent scalable interactive neural diagram app querying `/api/v1/architecture/*` & WS `/api/v1/ws/telemetry` with full 36L/32L overview, progressive layer expansion (`Q/K/V/O/Gate/Up/Down/RMSNorm`), circular neurons, edge lines, active/dimmed model transitions, real activation highlights, and neuron/connection/weight inspection.
- **Stage 5 — Neural Visualizer B (`neural-visualizer-full/`, Port `5175`):** Build independent WebGL2 instanced GPU renderer attempting simultaneous neuron & connection rendering across all layers, computing real element counts vs browser hardware limits (`MAX_TEXTURE_SIZE`, `GL_MAX_*`, JS heap), reporting `FULL` vs `HARDWARE_BOUNDED_PARTIAL` + deferred counts honestly, live FPS, progressive initialization, cancellation, context-loss recovery, and real neuron/connection hit-testing.
- **Stage 6 — GPU Rendering Optimization & Telemetry Hardening:** Benchmark & tune WebGL2 instancing, vertex batching, spatial index hit-testing, and WS backpressure across Qwen2.5-3B and SmolLM2-360M without blocking PyTorch CUDA execution.
- **Stage 7 — Comprehensive Testing (Unit, API, Security & Real-Browser E2E):** Write dedicated backend unit/security suites + live Playwright/Chrome CDP E2E tests driving all 3 ports (`5173`, `5174`, `5175`) simultaneously against one backend (`8000`) through normal Qwen chat, PASS1 -> SmolLM2 -> restore Qwen, Visualizer A/B model sync, PASS2 persistence -> PASS3 restore, invalid password rate limit, and failure/safe-state telemetry; run full regression suite (`backend/tests` + legacy `phase7_browser_e2e.py --phase8`).
- **Stage 8 — Performance Comparison & Final Documentation (`docs/ui_redesign/*.md`):** Measure objective side-by-side metrics across Visualizers A & B for Qwen & SmolLM2 and complete all 15 documents in `docs/ui_redesign/`.

---

## Affected Files List

### Modified Backend Files (Surgical Extensions Only)
- `backend/app/core/config.py` — CORS origins including `:5173`, `:5174`, `:5175`
- `backend/app/core/logging.py` — Redact active `PASS1_PASSWORD` / `PASS2_PASSWORD` / `PASS3_PASSWORD` if ever formatted into logs
- `backend/app/storage/database.py` — Add `conversations` & `messages` SQLite tables
- `backend/app/models/hooks.py` — Add optional component-level projection hooks (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) cleanly
- `backend/app/models/loader.py` — Add `stream_text(...)` backed by `TextIteratorStreamer` while preserving `generate_text(...)`
- `backend/app/security/command_controller.py` — Add env password dispatch, one-shot arming, execution stage tracking, model transition log, and gated SmolLM2 conversational text fallback while preserving all existing signatures
- `backend/app/hidden_capability/crypto_gated_executor.py` — Add `execute_conversational_gated(...)` helper for natural-language prompts during PASS1/PASS2 on untouched SmolLM2 behind `KeccakF1600TensorCore` + `v4` AEAD
- `backend/app/api/{chat.py,router.py}` — Include new routers, SSE stream endpoint, enhanced WS transition telemetry
- `backend/app/main.py` — Validate `.env` command credentials on startup, wire `ChatStore` & `ArchitectureExtractor`
- `.env.example` & local gitignored `.env`

### New Backend Files
- `backend/app/security/env_commands.py` — `EnvCommandCredentialManager`
- `backend/app/storage/chat_store.py` — Conversation & message SQLite repository with strict `rendered_by_model` storage
- `backend/app/services/architecture_extractor.py` — Authoritative versioned (`arch_v1`) transformer extraction + neuron/connection pagination + safe weight slice reader
- `backend/app/api/architecture.py` — `/api/v1/architecture/*` REST endpoints
- `backend/app/api/conversations.py` — `/api/v1/conversations/*` + `/api/v1/chat/stream` endpoints

### New Frontend Applications
- `chat-app/` (Port `5173`) — Standalone Vite + React 19 + TS ChatGPT-style conversational frontend
- `neural-visualizer-scalable/` (Port `5174`) — Standalone Vite + React 19 + TS Visualizer A (Scalable complete architecture)
- `neural-visualizer-full/` (Port `5175`) — Standalone Vite + React 19 + TS Visualizer B (WebGL2 full-detail GPU rendering)

### Preserved Unchanged Legacy / Research Directories
- `frontend/` (existing Phase 6–8.4.2 research workbench preserved intact)
- `backend/app/security/{artifact_aead.py,dpapi.py,replay_guard.py,secret_store.py}` (untouched)
- `backend/app/digital_locker/*` (untouched)
- `models/phase8_4_crypto_artifacts/*`, `models/phase8_4_2_crypto_artifacts/*`, `experiments/*` (untouched)

### Tests & Documentation
- `backend/tests/test_ui_redesign_architecture_and_chat.py`
- `research/ui_redesign/verify_three_apps_e2e.py` (real Chrome CDP E2E + performance measurement across `:5173`, `:5174`, `:5175`)
- `docs/ui_redesign/*.md` (`15` required documents)
