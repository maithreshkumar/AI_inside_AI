# Phase 7.1 Concurrency, Locking & Cancellation Verification Plan (Workstream A)

**Scope:** Verify every inference, swap, lifecycle transition, keystore mutation, and shutdown path in `E:\AI inside AI\backend\app` obeys:

`HardenedCommandController._lock` (async) -> `SingleSlotSwapManager._lock` (async) -> `TransformersModelLoader._worker_lock` (`threading.RLock`)

---

## 1. Entry-Point & Lock Coverage Matrix (Workstream A1 Audit)

Inspected across `backend/app/api/*.py`, `backend/app/security/command_controller.py`, `backend/app/models/{loader,swap_manager}.py`, `backend/app/hidden_capability/registry.py`, and `backend/app/main.py`:

| Entry Point / Operation | Call Chain | Locks Acquired (in Order) | Can Bypass Shared Worker Safety? | Exception / Cancel Safety | Status |
|---|---|---|---|---|---|
| `POST /api/v1/chat` (`normal_chat`) | `chat.py` -> `handle_request` -> `ensure_model_a_ready` -> `_run_model_generation_locked` | `ctrl._lock` -> `swap._lock` -> `loader._worker_lock` | No | `_run_worker_cancellable_safe` drains thread before releasing `ctrl._lock` | **PARTIALLY VERIFIED** (Mocked thread tested; real GPU `StoppingCriteria` & HTTP disconnect unverified) |
| `POST /api/v1/chat` (`pass1` host) | `chat.py` -> `activate_oneshot_hidden_y` -> `_run_worker_cancellable_safe` -> `registry.execute_sync` -> `_restore_model_a_locked` | `ctrl._lock` -> [`loader._worker_lock`] -> `swap._lock` -> `loader._worker_lock` | **Caveat:** `registry.execute_sync` calls `loader.load`/`unload` without acquiring `swap._lock`; safe *only* while caller holds `ctrl._lock` | `finally:` checks `worker_busy`; drains before restore; skips `unload` & enters safe state if busy | **PARTIALLY VERIFIED** (Tested with CPU 32x32 mock, not real CUDA SmolLM2->Qwen restore under cancel) |
| `POST /api/v1/chat` (`pass1` standalone) | `chat.py` -> `activate_oneshot_hidden_y` -> `registry.execute_sync("STANDALONE_FALLBACK")` | `ctrl._lock` only (when `executor_registry` is active) | **Yes (Minor):** Standalone CPU path in `registry.py:279-299` omits `loader._worker_lock` / `worker_busy` (safe for CPU-only non-CUDA circuit, unless `_standalone_exec` rotates concurrently) | `finally:` restores Model A under `ctrl._lock` | **PARTIALLY VERIFIED** |
| `POST /api/v1/chat` (`pass2` activate & persistent) | `chat.py` -> `activate_persistent_hidden_y` / persistent branch -> `_execute_hidden_y` | `ctrl._lock` -> [`loader._worker_lock`] | No (when host-backed) | Unseals & zeros key in `finally:`; `_run_worker_cancellable_safe` drains thread | **PARTIALLY VERIFIED** (Concurrent persistent standalone tested; persistent GPU host cancel untested) |
| `POST /api/v1/chat` (`pass3`) | `chat.py` -> `deactivate_hidden_y_and_restore_model_a` -> `_restore_model_a_locked` | `ctrl._lock` -> `swap._lock` -> `loader._worker_lock` | No | Enters `MODEL_A_UNAVAILABLE_SAFE_STATE` on swap fault | **VERIFIED (Mock)** / **NOT VERIFIED (Live GPU)** |
| `POST /api/v1/benchmark/chat` | `chat.py` -> `ctrl.run_benchmark_model_b_chat` -> `swap_to(MODEL_B)` -> `_run_model_generation_locked` | `ctrl._lock` -> `swap._lock` -> `loader._worker_lock` | No | Serialized against `/chat`; timeout triggers worker drain cleanly | **PARTIALLY VERIFIED** |
| `POST /api/v1/security/provision-local-keystore` | `chat.py` -> `keystore.save` -> `ctrl.register_executor(Standalone)` | **NONE** (`ctrl._lock` not acquired!) | **GAP FOUND:** Replaces `_standalone_exec` outside `ctrl._lock` | Sync file write + object swap | **NOT VERIFIED (Race Edge)** |
| FastAPI `lifespan` Shutdown | `main.py` exit `yield` -> `ctrl._lock` -> checks `not loader.worker_busy` -> `loader.unload()` | `ctrl._lock` -> `loader._worker_lock` | No, **unless** app receives `SIGINT` before Uvicorn drains in-flight request causing `ctrl._lock` wait timeout | Skips unload if `worker_busy` True | **NOT VERIFIED** |
| Read-Only Endpoints (`/health`, `/status`, `/executors`, `/visualizer/*`, `/ws/telemetry`) | Direct reads of `status()`, `_telemetry_by_origin`, `compute_diff_from_saved_artifact` | None (read-only snapshot) | Does not execute models or mutate GPU weights | Atomic Dict replacement under GIL; WS polling sleeps `1.5s` | **PARTIALLY VERIFIED** (Check frame coherence during swap) |

### Deadlock & Lock-Order Invariance Check
- Consistent acquisition order (`ctrl._lock` -> `swap._lock` -> `loader._worker_lock`) holds across every controller method.
- `loader._worker_lock` is `threading.RLock()` (re-entrant on the owning thread), preventing `load()` calling `self.unload()` from deadlocking.
- **Architectural Gap to Close in Phase 8.1:** `provision_local_keystore` should acquire `ctrl._lock` before mutating `ctrl._executors` / `registry._standalone_exec`, AND `registry.execute_sync` should assert or acquire `ctrl._lock` ownership policy cleanly (no external endpoint may bypass `ctrl._lock` to call `swap_manager.swap_to` or `registry.execute_sync`).

---

## 2. Worker Lifecycle, Timeout & Cancellation Analysis (Workstream A2)

| Question | Current Implementation Behavior | Missing Evidence / Risk |
|---|---|---|
| **What constitutes a completed worker?** | `_run_worker_cancellable_safe` awaits `worker_task` finishing its thread function AND `loader.set_worker_busy(False)` inside `finally:` while holding `loader._worker_lock`. | Verify under real CUDA `Qwen2.5-3B` / `SmolLM2` forward passes where `torch.cuda.synchronize()` runs before returning. |
| **Can `worker_busy` become stale?** | Set inside `try: ... finally: loader.set_worker_busy(False)`. Could ONLY remain `True` if a C/CUDA extension hangs indefinitely inside `generate()` or `load()`. | If a drain timeout expires, `worker_busy` accurately stays `True` so `swap_to` refuses cleanup until finished — **never** cleared speculatively. Must test recovery or explicit blocked `503` behavior if `worker_busy` stays `True`. |
| **Can a worker outlive an aborted API request?** | **Yes**, deliberately: HTTP client disconnect / `asyncio.wait_for` cannot kill CUDA kernels. The coroutine sets `cancel_event`, drains up to `_worker_drain_timeout_s` (`30s`), and restores Model A *only* after thread exit (or enters safe state). | Verify FastAPI / Uvicorn client TCP abort (`disconnect`) propagates `CancelledError` through `handle_request` cleanly *after* worker drain rather than prematurely firing background teardown. |
| **Can restoration begin while old worker uses CUDA?** | Guarded both by `_run_worker_cancellable_safe` awaiting thread exit AND `swap_manager.swap_to` rejecting `if self.loader.worker_busy`. | **Needs real-GPU proof** with `torch.cuda` active ops. |
| **Can shutdown run while a worker is active?** | `main.py` lifespan waits for `ctrl._lock`, checks `if not loader_obj.worker_busy: loader_obj.unload()`. | Verify Uvicorn graceful shutdown vs `ctrl._lock` wait cleanly under an active `generate_text` request. |

---

## 3. Deliverable A — Phase 8.1 Verification Matrix

| Test | Existing Evidence | Missing Evidence | Proposed Method | Pass Criteria | Current Status |
|---|---|---|---|---|---|
| **V1. Real GPU `/chat` vs `/benchmark/chat` vs `pass1` Interleaving** | Mocked `test_p0_concurrency...` (`0.05s` CPU sleep) | Live CUDA `Qwen2.5-3B` + `SmolLM2-360M` concurrent HTTP burst on RTX 4050 | Launch 3 concurrent async `httpx` requests (`/chat`, `/benchmark/chat`, `pass1 HOST_WEIGHT_ONLY_SMOLLM2`); instrument CUDA allocated VRAM + timestamps | `VRAM` never exceeds single-model peak (`<2.6 GiB`); zero `500` errors; final state `normal_model_a` with Qwen resident | **PARTIALLY VERIFIED** |
| **V2. Real CUDA Generation Cancellation via Client Disconnect & `StoppingCriteria`** | Mock matrix loop check (`_MockHostRegistry`) | Live HuggingFace `StoppingCriteria` interrupting `Qwen2.5-3B` decode on token step; TCP disconnect during GPU generation | Issue `/chat` (`max_new_tokens=96`), abort client TCP socket at `150ms`, verify server drain logs + `cancelled_early=True` + Model A remains intact | Worker finishes current CUDA step cleanly, `cancelled_early=True` observed, `worker_busy=False`, zero CUDA exceptions, next request succeeds | **NOT VERIFIED** |
| **V3. Real GPU `pass1` Timeout Drain Before Restore** | CPU mock `delay_s=0.35, timeout=0.05` (`test_phase7_1_hardening.py`) | Real PyTorch GPU kernel executing past timeout threshold during `pass1` | Set short timeout on test controller (`0.1s`) while real SmolLM2 `HOST_WEIGHT_ONLY` executes (`~0.9s`); inspect timestamps | HTTP returns `504`; Model A restore `load` timestamp strictly `>=` worker thread exit timestamp; final state `normal_model_a` | **PARTIALLY VERIFIED** |
| **V4. Request Rejection While Hung Worker Remains Busy (`A3`)** | Mock `hung` test waited `0.55s` sequentially *after* `TimeoutError` before checking `SafeStateUnavailableError` | Live **overlapping** HTTP request arriving *while* slow/blocked worker still holds `worker_busy=True` beyond drain deadline | Hold worker with controlled barrier; trigger `pass1` timeout (`drain=0.05s`); while barrier is still held, send `/chat`, `/benchmark/chat`, and `pass3` | All new requests fail closed (`503 SafeStateUnavailableError` or `423/503 WorkerBusy`); zero `unload()` calls while barrier held; Model B never serves traffic | **PARTIALLY VERIFIED** |
| **V5. Graceful Shutdown Under Active Worker** | Static code review of `main.py:41-48` | Runtime test triggering `TestClient` / ASGI lifespan exit during in-flight worker | Spawn async worker holding `_worker_lock` for `0.3s`; initiate ASGI lifespan shutdown; trace `worker_exit` vs `unload` order | Shutdown awaits `ctrl._lock` drain (or skips `unload` cleanly if still busy); zero crash or unhandled task exception | **NOT VERIFIED** |
| **V6. Keystore Provisioning Lock Safety** | Code inspection caught missing `ctrl._lock` in `provision_local_keystore` | Concurrency test rotating keystore mid-`pass2` `STANDALONE_FALLBACK` burst | Guard endpoint cleanly inside `ctrl._lock` in Phase 8.1; test concurrent `provision-local-keystore` + `pass2` `STANDALONE_FALLBACK` | Zero exceptions or torn trigger key / executor pairs across 20 rapid iterations | **NOT VERIFIED** |
