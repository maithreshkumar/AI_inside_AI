# API Contracts (`arch_v1` + Conversations + Streaming)

## 1. Architecture Endpoints ([`backend/app/api/architecture.py`](file:///E:/AI%20inside%20AI/backend/app/api/architecture.py))

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/architecture/models` | Catalog of `model_a` & `model_b` metadata (`arch_v1`), active runtime state, execution stage, transition log |
| `GET` | `/api/v1/architecture/{model_key}` | Full extracted architecture (`layers[]` + `components[]` + `endpoints` + `hidden_subsystem`) |
| `GET` | `/api/v1/architecture/{model_key}/layers/{layer_idx}` | Component breakdown & directed internal dataflow graph (`internal_edges`) for one layer |
| `GET` | `/api/v1/architecture/{model_key}/layers/{layer_idx}/neurons` | Paginated neuron descriptors (`offset`, `limit <= 256`) + real hook activations when captured |
| `GET` | `/api/v1/architecture/{model_key}/layers/{layer_idx}/connections` | Paginated incoming edges + scalar weight slices (`include_weights=true`, zero fabrication) |

## 2. Conversation & Command Endpoints ([`backend/app/api/conversations.py`](file:///E:/AI%20inside%20AI/backend/app/api/conversations.py))

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/conversations` | List persisted conversations sorted by `updated_at DESC` |
| `POST` | `/api/v1/conversations` | Create conversation (`{"title": "..."}`) |
| `GET` | `/api/v1/conversations/{id}` | Load full thread with `rendered_by_model`, `routed_target`, `lifecycle_state`, `gate_verified` |
| `PATCH` | `/api/v1/conversations/{id}` | Rename conversation thread |
| `DELETE` | `/api/v1/conversations/{id}` | Permanently delete conversation and cascaded messages |
| `POST` | `/api/v1/commands/activate` | Constant-time backend verification of `PASS1` / `PASS2` / `PASS3` password (`401`/`429`/`503`) |
| `POST` | `/api/v1/conversations/{id}/messages` | Non-streaming send with command interception & persisted provenance |
| `POST` | `/api/v1/chat/stream` | `text/event-stream` SSE (`command`, `start`, `token`, `done`, `error`) |

## 3. WebSocket Telemetry ([`backend/app/api/chat.py`](file:///E:/AI%20inside%20AI/backend/app/api/chat.py))

- `WS /api/v1/ws/telemetry` — Live `1.5s` push frames with runtime swap, lifecycle, execution stage, transition log, GPU VRAM, and RAM telemetry.
