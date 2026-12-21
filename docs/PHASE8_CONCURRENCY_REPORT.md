# Phase 8.1 Concurrency Hardening & Stress Verification Report

**Status:** COMPLETE (Verified by deterministic V1–V8 barrier/HTTP tests + live RTX 4050 GPU stress execution)

---

## 1. Fixes Implemented in Phase 8.1

1. **`POST /api/v1/security/provision-local-keystore` Lock Gap Closed (`A1`):**
   - Added `HardenedCommandController.provision_local_keystore()` in [command_controller.py](file:///E:/AI%20inside%20AI/backend/app/security/command_controller.py) and wired [chat.py](file:///E:/AI%20inside%20AI/backend/app/api/chat.py).
   - Performs CPU-heavy Argon2id hashing *before* acquiring `ctrl._lock`, then holds `ctrl._lock` (and `loader._worker_lock` when rotating `StandaloneFallbackExecutor`) to eliminate torn keystore/executor rotation under concurrent requests.
2. **Pre-Lock & Post-Lock Busy-Worker Fail-Closed Rejection (`A3`, `V4`, `V5`):**
   - Added `_worker_draining` flag around interrupted worker drain and `_prelock_unsafe_check()` / `_reject_if_unsafe_worker_active()` across `handle_request`, `activate_oneshot_hidden_y`, `activate_persistent_hidden_y`, `deactivate_hidden_y_and_restore_model_a`, `run_benchmark_model_b_chat`, and `provision_local_keystore`.
   - New requests arriving while a drained worker exceeds timeout or remains active reject immediately with `SafeStateUnavailableError` (**`HTTP 503`**), never stalling behind an orphaned GPU thread or bypassing `worker_busy`.
3. **Uniform Lock Coverage on `STANDALONE_FALLBACK`:**
   - Wrapped CPU `STANDALONE_FALLBACK` execution in [registry.py](file:///E:/AI%20inside%20AI/backend/app/hidden_capability/registry.py) with `loader.worker_lock` and `loader.set_worker_busy(True/False)`.
4. **Lifespan Safe Shutdown & Telemetry Diagnostics:**
   - [main.py](file:///E:/AI%20inside%20AI/backend/app/main.py) checks `ctrl.is_worker_draining()` or `loader_obj.worker_busy` on ASGI exit, skipping unsafe `unload()` and entering `MODEL_A_UNAVAILABLE_SAFE_STATE` if busy.
   - `/api/v1/system/status` and `/api/v1/lifecycle/status` now report `worker_busy` and `worker_draining`.

---

## 2. Entry-Point Lock Coverage Matrix (`A2`)

Lock Hierarchy: `ctrl._lock` (async) -> `swap_manager._lock` (async) -> `loader._worker_lock` (`threading.RLock`)

| Entry Point | Locks Acquired (Order) | Busy-Worker & Safe-State Check | Cancel / Exception Behavior | Status |
|---|---|---|---|---|
| `POST /api/v1/chat` (`normal_chat`) | `ctrl._lock` -> `swap._lock` -> `loader._worker_lock` | Pre-lock + inside-lock `_reject_if_unsafe_worker_active()` | `StoppingCriteria` + worker drain before lock release; safe state if drain fails | **VERIFIED** |
| `POST /api/v1/chat` (`pass1` host / standalone) | `ctrl._lock` -> `loader._worker_lock` -> `swap._lock` -> `loader._worker_lock` | Pre-lock + inside-lock checks + pre-flight `is_available()` | Drains worker; skips `unload()` if stuck; otherwise restores Model A cleanly | **VERIFIED** |
| `POST /api/v1/chat` (`pass2` activate & persistent) | `ctrl._lock` -> `loader._worker_lock` | Pre-lock + inside-lock checks | Unseals & zeros key in `finally:`; drains worker | **VERIFIED** |
| `POST /api/v1/chat` (`pass3`) | `ctrl._lock` -> `swap._lock` -> `loader._worker_lock` | Rejects `pass3` (`503`) if worker is still busy | Enters `MODEL_A_UNAVAILABLE_SAFE_STATE` if Model A fails | **VERIFIED** |
| `POST /api/v1/benchmark/chat` | `ctrl._lock` -> `swap._lock` -> `loader._worker_lock` | Pre-lock + inside-lock checks + `state == NORMAL_MODEL_A` | Serialized against `/chat`; never overlaps CUDA load/inference | **VERIFIED** |
| `POST /api/v1/security/provision-local-keystore` | `ctrl._lock` -> `loader._worker_lock` (executor swap) | Pre-lock + inside-lock checks; Argon2 KDF runs outside lock | Authorizes rotation before mutating keystore & `StandaloneFallbackExecutor` | **VERIFIED** |
| `swap_manager.swap_to()` (internal/direct) | `swap._lock` -> `loader._worker_lock` | Refuses swap with `ModelSwapError` if `loader.worker_busy` is True | Enters `MODEL_A_UNAVAILABLE_SAFE_STATE` on error | **VERIFIED** |
| FastAPI `lifespan` Shutdown | `ctrl._lock` -> `loader._worker_lock` (only if idle) | Skips `unload()` if `worker_busy` or `worker_draining` | Logs safe-state warning instead of racing CUDA teardown | **VERIFIED** |

---

## 3. Stress Test & Live GPU Evidence (`V1–V8`)

### A. Deterministic Stress Suite ([test_phase8_1_concurrency_stress.py](file:///E:/AI%20inside%20AI/backend/tests/test_phase8_1_concurrency_stress.py)) — **`3 passed in 22.09s`**
- **V1 (Concurrent burst):** Simultaneous `normal_chat`, `benchmark_chat`, and `pass1` serialized cleanly (`max_concurrent_inference <= 1`, `max_active_workers <= 1`, `unload_while_busy_violations == []`).
- **V2 & V3 (Timeout & cancellation):** Interrupted worker sets `worker_drained=True`, clears `worker_busy=False`, restores `NORMAL_MODEL_A`.
- **V4 & V5 (Busy worker beyond drain):** Overlapping `/chat`, `/benchmark/chat`, `pass3`, `provision-local-keystore`, and `swap_to` rejected immediately with `SafeStateUnavailableError` (`HTTP 503`) / `ModelSwapError` while barrier held `worker_busy=True`.
- **V6 (Shutdown while busy):** ASGI lifespan exit skipped `unload()`, preserving zero busy violations.
- **V7 (Concurrent keystore rotation):** Concurrent `provision_local_keystore` + inference succeeded without errors.
- **V8 (Worker exception):** Released locks cleanly and recovered to `NORMAL_MODEL_A`.

### B. Live RTX 4050 GPU/HTTP Evidence ([gpu_concurrency_stress.py](file:///E:/AI%20inside%20AI/research/phase8/gpu_concurrency_stress.py) -> [phase8_1_concurrency_report.json](file:///E:/AI%20inside%20AI/experiments/results/phase8/phase8_1_concurrency_report.json)) — **`Command exited with code 0`**
1. **Concurrent Live GPU Burst (`/chat` Qwen2.5-3B + `/benchmark/chat` SmolLM2-360M + `pass1 HOST_WEIGHT_ONLY_SMOLLM2`):** All 3 returned `HTTP 200` in `31.353 s`; peak CUDA allocated VRAM **`2020.57 MiB`**; final state `normal_model_a`.
2. **Live CUDA Decode Cancellation (`Qwen2.5-3B-Instruct`, `max_new_tokens=96`):** Aborted at `0.45 s`; `StoppingCriteria` drained cleanly in `0.022 s` (`worker_drained=true`, `worker_busy=false`); follow-up `/chat` returned `HTTP 200`.
3. **Live GPU `pass1 HOST_WEIGHT_ONLY_SMOLLM2` Timeout Drain (`0.25 s` timeout):** HTTP returned `504`; controller drained worker (`worker_drained=true`, `worker_busy=false`) before restoring `Qwen/Qwen2.5-3B-Instruct` (`11.125 s` total).

**Honest Limitation:** Synchronous PyTorch/CUDA kernels cannot be forcibly pre-empted mid-kernel in CPython; cancellation takes effect cleanly at decode step boundaries / thread completion, with fail-closed `503` safe-state protection if a thread hangs beyond drain timeout.
