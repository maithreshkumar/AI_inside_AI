# Live Telemetry & WebSocket Synchronization

## 1. WebSocket Stream (`/api/v1/ws/telemetry`)

Implemented in [`backend/app/api/chat.py`](file:///E:/AI%20inside%20AI/backend/app/api/chat.py), pushing a structured JSON telemetry frame every `1.5s`:

- `event_id`: Monotonically increasing counter for new execution records.
- `lifecycle_state`: `normal_model_a`, `oneshot_hidden_y`, `persistent_hidden_y`, `restoring_model_a`, `model_a_unavailable_safe_state`.
- `execution_stage`: `idle`, `generating`, `verifying_crypto_gate`, `restoring_model_a`, `safe_state`.
- `armed_oneshot`: Boolean indicating whether `PASS1_PASSWORD` is armed for the next user prompt.
- `active_executor_id`: Currently executing hidden capability executor or `null`.
- `swap_status`: Resident `active_model_id`, `active_role`, `allocated_vram_mib`, `reserved_vram_mib`.
- `hook_records_cached`: Number of captured forward-pass hook telemetry tensors in session memory.
- `last_execution`: Latest `TelemetryProvenanceRecord` summary (`event_id`, `model_id`, `action`, `latency_ms`).
- `transition_events`: Recent state/model transitions (`from_model`, `to_model`, `stage`, `reason`, `timestamp_utc`).
- `gpu` / `ram`: Real host CUDA VRAM and process RSS readings via [`get_hardware_status()`](file:///E:/AI%20inside%20AI/backend/app/core/hardware.py).

## 2. Cross-App Synchronization Behavior

Both **Neural Visualizer A (:5174)** and **Neural Visualizer B (:5175)** maintain reconnecting WebSocket clients against `/api/v1/ws/telemetry` (proxied through Vite to `:8000`) so any chat turn, `PASS1` swap-and-restore, `PASS2` persistent activation, or `PASS3` restore invoked on **Chat App (:5173)** is reflected live across both visualizers without polling overhead.
