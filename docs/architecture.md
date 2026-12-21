# Architecture, Concurrency & Provenance Design (Phase 7.1 Hardened)

## 1. High-Level Runtime Topology

```text
React/TypeScript UI (Vite :5173)
  |-- REST (/api/v1/chat, /benchmark/chat, /executors, /visualizer/*, /experiments*)
  '-- WebSocket (/api/v1/ws/telemetry)  <-- bounded telemetry stream (event_id, hooks, RAM/VRAM)
        |
        v
FastAPI Backend (Uvicorn :8000)
  |-- HardenedCommandController (Argon2id + DPAPI AES-GCM; pass1/pass2/pass3 FSM)
  |     |-- Coarse async lifecycle lock (`ctrl._lock`) serializing ALL chat, pass1/2/3 & benchmark_chat
  |     |-- Per-origin TelemetryProvenanceRecord cache (`_telemetry_by_origin`)
  |     '-- Shielded worker-drain cancellation/timeout protocol
  |-- ExecutorRegistry
  |     |-- STANDALONE_FALLBACK (CPU, READY_CPU)
  |     |-- HOST_WEIGHT_ONLY_SMOLLM2 (Lazy CUDA single-slot patch via verified .safetensors)
  |     |-- HOST_ARCH_EXTENDED_SMOLLM2 (HISTORICAL_PHASE4_UNWIRED - preserved, disabled)
  |     '-- HOST_ARCH_EXTENDED_SMOLLM2_V2 (BLOCKED_OR_UNVALIDATED - feasibility gate failed)
  |-- SingleSlotSwapManager (`swap._lock`) + TransformersModelLoader (`loader._worker_lock`)
  |     '-- Strict 1-model-at-a-time CUDA residency (RTX 4050 6 GB VRAM budget)
  '-- HookCollector + VisualizerService + WeightDiffService
        '-- Genuine forward hooks & CPU float32 weight diffs with explicit provenance modes
```

## 2. Lock Hierarchy, Request Lifecycle & Cancellation Safety

All runtime state mutations and model executions follow a strict nested lock acquisition order to eliminate lock inversion, overlapping `/chat` vs `/benchmark/chat` swaps, and premature CUDA unloads:

1. **Lock Acquisition Order:**
   - **Outer Async Lock (`HardenedCommandController._lock`):** Acquired by `handle_request`, `activate_oneshot_hidden_y`, `activate_persistent_hidden_y`, `deactivate_hidden_y_and_restore_model_a`, `confirm_model_a_restored`, and `run_benchmark_model_b_chat`. Guarantees `/chat` (normal, `pass1`, `pass2`, `pass3`) and `/benchmark/chat` never interleave model swaps or active inference.
   - **Inner Async Swap Lock (`SingleSlotSwapManager._lock`):** Acquired only during `swap_to` / `ensure_model_a_ready` inside `ctrl._lock`. Refuses any swap with `ModelSwapError` + fail-closed `MODEL_A_UNAVAILABLE_SAFE_STATE` if `loader.worker_busy` is `True`.
   - **Synchronous Thread Lock (`TransformersModelLoader._worker_lock` — `threading.RLock`):** Acquired on worker threads across `load()`, `unload()`, `generate_text()`, and host-backed `ExecutorRegistry.execute_sync()`.
2. **Cancellation & Timeout Behavior (`_run_worker_cancellable_safe`):**
   - Python `asyncio.wait_for()` / `Task.cancel()` cannot preemptively kill a synchronous Python thread executing CUDA kernels mid-flight.
   - When timeout or `asyncio.CancelledError` strikes during worker execution:
     1. A shared `cancel_event` (`threading.Event`) signals cooperative early exit (checked by `TransformersModelLoader.generate_text` `StoppingCriteriaList` between decode steps and before post-load patching/inference).
     2. The controller **drains** `asyncio.shield(worker_task)` up to `_worker_drain_timeout_s` (`30.0 s`) BEFORE entering `_restore_model_a_locked()`, auditing that it awaited safe worker exit rather than falsely claiming immediate kernel abort.
     3. Only after `worker_busy == False` does `finally:` swap back to `NORMAL_MODEL_A` (`Qwen/Qwen2.5-3B-Instruct`, NF4). If a worker remains hung beyond `_worker_drain_timeout_s`, restoration skips `unload()` and transitions fail-closed to `MODEL_A_UNAVAILABLE_SAFE_STATE`.
3. **Graceful Lifespan Shutdown (`main.py`):**
   - On FastAPI shutdown, the app acquires `ctrl._lock` and verifies `not loader.worker_busy` before releasing CUDA/CPU model handles.

## 3. Telemetry & Weight-Difference Provenance

1. **Origin-Keyed Telemetry (`TelemetryProvenanceRecord`):**
   - Each forward pass stores its execution ID, UTC timestamp, `origin_model_id`, `origin_role`, `executor_id`, precision, layer/hidden metadata, `is_patched_host`, artifact SHA-256, and `HookCollector` records keyed by `origin_model_id`.
   - Model A restoration after `pass1` does **not** overwrite Model B's preserved `pass1` telemetry, and `/api/v1/visualizer/snapshot` filters hooks strictly by `origin_model_id`:
     - `model_override=model_a` never displays Model B's 32-layer telemetry (`UNAVAILABLE_FOR_SELECTED_MODEL` if Qwen has not executed).
     - `model_override=model_b` inspects Model B's preserved `pass1` telemetry cleanly after `pass1` even though Model A is back in VRAM (`UNLOADED_OR_OTHER_MODEL_ACTIVE`).
     - `STANDALONE_FALLBACK` reports `STANDALONE_NO_TRANSFORMER_HOOKS` (`0` transformer hooks).
     - `POST /api/v1/visualizer/clear-telemetry` explicitly invalidates stale caches.
2. **Weight-Difference Provenance (`WeightDiffService` & `/api/v1/visualizer/weight-differences`):**
   - Strictly separates:
     - `LIVE_PATCHED_RUNTIME` (`VERIFIED_LIVE_PATCHED_DIFF`): verified on patched `HOST_WEIGHT_ONLY_SMOLLM2` layers `30..31` during execution.
     - `PRISTINE_UNMODIFIED_RUNTIME`: active/latest Model B run was pristine `/api/v1/benchmark/chat`; `available=False` and zero layers highlighted as patched.
     - `SAVED_ARTIFACT_INSPECTION` (`VERIFIED_SAVED_ARTIFACT_INSPECTION`): explicit offline inspection of SHA-256 verified `.safetensors` slices on disk (`resident_model_patched=False`).
     - `NO_VERIFIED_DIFF_AVAILABLE` (`NO VERIFIED WEIGHT DIFFERENCE AVAILABLE`): Model A, standalone fallback, missing or SHA-256 mismatched files.

## 4. Security & Research Integrity Boundaries

- **Zero Silent Fallback:** Blocked or unavailable executors (`HOST_ARCH_EXTENDED_SMOLLM2`, `HOST_ARCH_EXTENDED_SMOLLM2_V2`) always return HTTP `409`.
- **Architecture V2 Status:** `HOST_ARCH_EXTENDED_SMOLLM2_V2` remains **`BLOCKED`** (`BLOCKED_OR_UNVALIDATED`) per empirical feasibility gate (`experiments/results/phase7_arch_v2_feasibility.json`, `overall_feasible: false`).
- **Secondary UI Honesty:** `ArchitecturePage` renders live runtime & HF cache readiness from `/api/v1/executors` + `/api/v1/system/status` separately from static SQLite `models_registry` defaults; `HiddenCapabilityPage` discloses static historical Phase 4 evidence alongside live Phase 7.1 executor status.
