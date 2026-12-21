# UI & Architecture Redesign — Repository Audit & Architecture Proposal

**Date:** 2026-12-02  
**Workspace:** `E:\AI inside AI`  
**Stage:** Stage 1 — Repository Audit & Architecture Proposal  

---

## 1. Current Architecture Diagram (Before Redesign)

```text
Browser (:5173) ─── Vite React 19 Workbench (Single Monolithic App: frontend/)
                       ├── /            OverviewPage (GPU/RAM/Security dashboards)
                       ├── /chat        ChatPage (research command prefix "pass1/2/3", executor picker, raw JSON, Model B bench)
                       ├── /visualizer  VisualizerPage (@xyflow/react block cards + 2 Canvas2D 32-bar charts + weight diff table)
                       ├── /hidden-capability, /architecture, /experiments, /results
                       │
                       ▼ HTTP REST (/api/v1/*) + WS (/api/v1/ws/telemetry)
FastAPI Backend (:8000) ─── backend/app/main.py
                       ├── HardenedCommandController (Argon2id + DPAPI keystore.dpapi + prefix pass1/2/3 + Origin Telemetry)
                       ├── SingleSlotSwapManager + TransformersModelLoader (RTX 4050 6 GB single slot)
                       │     ├── Model A: Qwen/Qwen2.5-3B-Instruct (NF4, 36L, d=2048)
                       │     └── Model B: HuggingFaceTB/SmolLM2-360M-Instruct (BF16/FP32, 32L, d=960)
                       ├── ExecutorRegistry
                       │     ├── HOST_CRYPTO_GATED_SMOLLM2 (Phase 8.4/8.4.2 XChaCha20-Poly1305 AEAD + 24r Keccak-f[1600])
                       │     ├── HOST_WEIGHT_ONLY_SMOLLM2 (Phase 7 sparse slice + external _oracle_locker)
                       │     ├── STANDALONE_FALLBACK (Phase 1 57L MLP_SwiGLU CPU)
                       │     └── V1 / V2 Blocked (HTTP 409)
                       ├── HookCollector (block-level suffixes only, 32 sampled dims)
                       ├── visualizer_service.py (hardcoded catalog dict + 38 block nodes)
                       └── SQLiteMetadataStore (models_registry, experiments, audit_events, artifact_replay_registry)
```

---

## 2. Existing Frontend & Backend Component Inventory

| Layer | File / Module | Verified Status | Role in Current System |
|---|---|---|---|
| **Backend Core** | `backend/app/main.py`, `core/{config.py,hardware.py,logging.py}` | Functional | FastAPI app lifecycle, CUDA/RAM inspection, JSON structured logging with secret scrubbing |
| **Model Runtime** | `backend/app/models/{loader.py,swap_manager.py}` | Functional | Single-slot CUDA model loading/unloading, NF4/BF16/FP32 support, `worker_lock`, `StoppingCriteria` cancellation (`generate_text` non-streaming only) |
| **Telemetry & Inspection** | `backend/app/models/{hooks.py,inspector.py}` | Partially Limited | `hooks.py` hooks only block suffixes (`self_attn`, `mlp`, `norm`) sampling 32 elements; `inspector.py` inspects basic dims without exporting structured layer/neuron/connection schemas |
| **Command & Security** | `backend/app/security/{command_controller.py,secret_store.py,dpapi.py,auth.py,artifact_aead.py,replay_guard.py,config.py}` | Functional | Argon2id operator credential + Windows DPAPI keystore + XChaCha20-Poly1305 v4 AEAD + SQLite anti-rollback; lacks `.env` `PASS1_PASSWORD`/`PASS2_PASSWORD`/`PASS3_PASSWORD` recognition |
| **Hidden Executors** | `backend/app/hidden_capability/{registry.py,crypto_gated_executor.py,subspace_embedder.py,standalone.py,arch_extended.py}` | Functional | `HOST_CRYPTO_GATED_SMOLLM2` (v4 AEAD + Keccak-f[1600]), `HOST_WEIGHT_ONLY_SMOLLM2`, `STANDALONE_FALLBACK`; `_parse_bits` currently rejects free-form text unless extended carefully for gated host text execution |
| **API Routers** | `backend/app/api/{chat.py,visualizer.py,models.py,executors.py,experiments.py,health.py,router.py}` | Partially Limited | Blocking `/api/v1/chat`, WS `/api/v1/ws/telemetry` (1.5s poll loop), `/api/v1/visualizer/{architecture,snapshot,weight-differences}`; missing chat conversation DB persistence, SSE streaming, `.env` password routing, and paginated neuron/connection endpoints |
| **Database** | `backend/app/storage/database.py` | Missing Chat Schema | Stores metadata, audit events, and v4 replay registry; no `conversations` or `messages` tables |
| **Frontend Workbench** | `frontend/src/*` (`7` pages on `:5173`) | Monolithic Research UI | Mixes chat, cryptographic controls, dashboards, and ReactFlow block diagrams into one multi-route workbench |

---

## 3. Existing Neural Visualization Implementation Assessment

Inspection of `frontend/src/pages/VisualizerPage.tsx` (`651` lines) and `backend/app/services/visualizer_service.py` (`425` lines) establishes:
1. **What works cleanly:** Strict provenance isolation (origin-keyed telemetry never mixes Qwen and SmolLM2 hooks; idle shows zero fake activity; weight differences verify untouched vs patched slices accurately; WebSocket connects cleanly).
2. **What is missing or limited:**
   - **Block-box cards instead of neural topology:** Renders 1 box per transformer layer (`Block 0..N`) in a static 6-column grid (`@xyflow/react`) rather than circular neurons, component projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`, norms), and layer-to-layer edges.
   - **Hardcoded architecture metadata:** `build_architecture_catalog()` returns static Python dicts rather than extracting real `num_hidden_layers`, `hidden_size`, `intermediate_size`, head topology, tied embeddings, tensor shapes, and parameter counts directly from HuggingFace configs / loaded PyTorch modules.
   - **No individual neuron or connection inspection:** Cannot expand a layer into components/neurons, click an individual neuron for runtime activation metadata, or click a connection to inspect real weight references/sampled values.
   - **No full-detail GPU rendering engine:** No WebGL2/WebGPU instanced renderer, hardware capability probe, element accounting (`represented` vs `rendered` vs `deferred`), FPS counter, or memory/cancellation guardrails.

---

## 4. Gap Analysis

1. **Application Separation:** Currently 1 monolithic dashboard (`frontend/` `:5173`) instead of 3 independent user-facing web applications:
   - `chat-app/` (`:5173`) — minimal ChatGPT-style UI without research clutter.
   - `neural-visualizer-scalable/` (`:5174`) — complete architecture with scalable progressive detail.
   - `neural-visualizer-full/` (`:5175`) — GPU-accelerated full-detail simultaneous rendering experiment.
   *(Preserving existing `frontend/` intact on disk ensures Phase 6–8.4.2 research tests & dist checks remain green.)*
2. **Backend Chat Persistence & Streaming:** Needs SQLite `conversations` + `messages` tables, CRUD endpoints, SSE token streaming (`TextIteratorStreamer`), and persisted authoritative `rendered_by_model` attribution.
3. **Environment-Based Command Passwords (`.env`):** Needs `PASS1_PASSWORD`, `PASS2_PASSWORD`, `PASS3_PASSWORD` validated at backend startup (non-placeholder, distinct, never exposed to Vite/React/LLM/logs) while preserving `CommandController` DPAPI key unsealing, rate limiting, and fail-closed restore semantics.
4. **Shared Authoritative Architecture Extraction & Live Telemetry:** Needs `architecture_extractor.py` (`arch_v1` schema), paginated `/api/v1/architecture/*` endpoints serving bounded neuron/connection/weight-slice metadata, component-level `HookCollector` instrumentation, and immediate WS push on execution stage/model transitions.

---

## 5. Proposed Architecture (Three Independent Apps + Unified Research Backend)

```text
                 ┌──────────────────────────────┐
                 │  chat-app/        (Port 5173)│  Minimal ChatGPT-style UI
                 │  Sidebar, MD, Stream, Attr.  │  Links -> :5174, :5175
                 └──────────────┬───────────────┘
                                │ REST + SSE (/api/v1/chat/*)
┌───────────────────────────┐   │   ┌───────────────────────────────────┐
│neural-visualizer-scalable/│   │   │neural-visualizer-full/            │
│(Visualizer A, Port 5174)  │   │   │(Visualizer B, Port 5175)          │
│Progressive SVG/Canvas2D   │   │   │WebGL2 Instanced Neurons + Edges   │
│Full Graph -> Layer ->     │   │   │GPU Limits, FPS, Element Budget,   │
│Components -> Neurons/Weights  │   │Progressive Init & Crash Recovery  │
└─────────────┬─────────────┘   │   └─────────────────┬─────────────────┘
              │                 ▼                     │
              └─────► FastAPI Backend (Port 8000) ◄───┘  REST + WS (/api/v1/ws/telemetry)
                       ├── CommandController + EnvCommandPasswords (PASS1/2/3 in .env) + DPAPI/AEAD v4
                       ├── SingleSlotSwapManager + TransformersModelLoader (Streaming + HookCollector)
                       ├── ArchitectureExtractor (arch_v1 live HF config + PyTorch module tree)
                       └── SQLiteMetadataStore (+ conversations & messages)
```

---

## 6. Risk Assessment & Mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| Breaking existing Phase 0–8.4.2 pytest (`79/79`) or Chrome CDP (`16/16`) suites | Medium | Preserve existing `/api/v1/chat`, `/api/v1/visualizer/*`, `CommandController` prefix APIs, and `frontend/dist/` untouched; add new clean routes under `/api/v1/conversations*`, `/api/v1/chat/stream`, and `/api/v1/architecture*`. |
| `.env` strict validation breaking isolated unit tests that don't load `.env` | Medium | Keep `.env` password enforcement active cleanly via dedicated `CommandPasswordSettings` (validating `.env` on FastAPI startup cleanly when present or configured, with `.env` present in workspace root & gitignored, and isolated fixture overrides in unit tests). |
| Browser GPU / VRAM OOM when Visualizer B attempts rendering full 3.09B / 362M parameter graphs | High | Query actual WebGL2 limits + compute exact element counts first; enforce adaptive batched GPU buffer caps with strict `represented` vs `rendered` vs `deferred` reporting, chunked `requestAnimationFrame` upload, cancellation token, and WebGL `webglcontextlost` recovery. |
| Blocking LLM CUDA worker from visualization weight/architecture requests | Medium | Read `arch_v1` shapes from `AutoConfig` / cached specs when model not resident; wrap resident parameter slice reads under non-destructive brief read or cached summaries without triggering VRAM loads or swaps. |
| Accidentally logging or storing `PASS1/2/3` passwords | Low | Match passwords BEFORE creating `messages` DB rows or calling `logger`/LLM; extend `logging.py` secret redactor for active env passwords. |
