# UI Redesign & Two-Visualizer Master Checklist (`docs/ui_redesign/TODO.md`)

- [x] **Stage 1:** Repository audit, gap analysis, proposed architecture, affected-files matrix, and risk assessment (`ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `TODO.md`).
- [x] **Stage 2:** Authoritative `arch_v1` backend `ArchitectureExtractor`, component-level `HookCollector`, `/api/v1/architecture/*` bounded endpoints, and WS transition/stage telemetry.
- [x] **Stage 3:** Backend `.env` `PASS1/2/3` credential validator, SQLite `conversations`/`messages` store, SSE streaming, PASS1/PASS2/PASS3 command flow with real attribution, and independent `chat-app/` on `:5173`.
- [x] **Stage 4:** Independent `neural-visualizer-scalable/` (Visualizer A) on `:5174` (complete diagram + scalable layer/neuron/connection/weight inspection + active/dimmed sync).
- [x] **Stage 5:** Independent `neural-visualizer-full/` (Visualizer B) on `:5175` (WebGL2 instanced GPU renderer + hardware limits + element budgeting + cancellation/recovery).
- [x] **Stage 6:** Live GPU rendering optimization & telemetry synchronization validation across Qwen2.5-3B & SmolLM2-360M.
- [x] **Stage 7:** Unit tests, security regression tests, frontend builds (`chat-app`, `neural-visualizer-scalable`, `neural-visualizer-full`), legacy `pytest` & `phase7_browser_e2e --phase8` checks, and live 3-port CDP E2E tests.
- [x] **Stage 8:** Live performance comparison & complete `docs/ui_redesign/*.md` (15 documents) + final evidence report.
