# AI Chat Application (`chat-app/` on Port `5173`)

> [!NOTE]
> Standalone ChatGPT-style conversational interface backed by `http://127.0.0.1:8000` without embedding visualization panels, logs, or command passwords.

## 1. Visual & Layout Structure

- **Left Sidebar (`260px`):**
  - **New chat** button (`POST /api/v1/conversations`) resetting to a fresh conversational thread.
  - Persisted conversation list ordered by recent activity (`GET /api/v1/conversations`), auto-titled from the first user prompt, selectable on click, and deletable with an explicit confirmation modal (`DELETE /api/v1/conversations/{conversation_id}`).
  - Compact external navigation footer links to:
    - [Neural Visualizer A (`http://127.0.0.1:5174`)](http://127.0.0.1:5174)
    - [Neural Visualizer B (`http://127.0.0.1:5175`)](http://127.0.0.1:5175)
- **Centered Conversation Thread:**
  - User bubbles aligned right; assistant turns aligned left with Markdown rendering (`react-markdown` + `remark-gfm`), fenced syntax blocks with language label + one-click Copy button, copy-full-response button, and streaming cursor animation during SSE token delivery.
  - **Subtle Backend Model Attribution:** Each completed assistant message displays `Rendered by <Actual Model>` strictly from backend execution provenance (`Qwen2.5-3B-Instruct`, `SmolLM2-360M-Instruct`, or `StandaloneFallback`), never hardcoded in frontend state.
- **Fixed Bottom Composer:**
  - Single-line-expanding multiline textarea (`Enter` submits, `Shift+Enter` inserts newline, `Stop generation` aborts active stream via `AbortController`).
  - Toggleable masked **Access key** mode (`type="password"`) or direct password entry — both validated exclusively on the backend.

## 2. Persistence & Reload Behavior

- Conversations and messages are persisted in SQLite (`conversations` and `messages` tables in [`backend/app/storage/database.py`](file:///E:/AI%20inside%20AI/backend/app/storage/database.py)) via [`ChatStore`](file:///E:/AI%20inside%20AI/backend/app/storage/chat_store.py).
- Reloading any historical conversation via `GET /api/v1/conversations/{conversation_id}` restores messages along with their backend-recorded `rendered_by_model`, `routed_target`, `lifecycle_state`, and `gate_verified` metadata.
- Submitted `PASS1_PASSWORD`, `PASS2_PASSWORD`, and `PASS3_PASSWORD` inputs are intercepted prior to `ChatStore.append_message(...)` and are never written to SQLite, chat history, or LLM prompts.

## 3. Standalone Run & Build

```powershell
# Development / proxy server on strict port 5173
cd "E:\AI inside AI\chat-app"
npm.cmd run dev

# Production bundle check
npm.cmd run build
```
