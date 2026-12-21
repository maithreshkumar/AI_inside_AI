# AI Inside AI — Dual-Model Hidden Capability Research Platform

An engineering and interpretability research platform investigating **weight-embedded and host-coupled neural circuits ("Hidden Capability Y")** inside transformer language models, featuring single-slot GPU model swapping, fail-closed capability gating, real forward-pass telemetry, and a three-level interactive neural visualizer.

## System Status (Phases 0–7)

| Scope | Status | Summary |
|---|---|---|
| Phases 0–3 | **COMPLETE** | Verified PyTorch CUDA runtime (`RTX 4050 6 GB VRAM`, `16 GB RAM`), Hugging Face local cache, Phase 1 circuit replication, SmolLM2-360M baseline, and Qwen2.5-3B NF4 <-> SmolLM2-360M BF16 swap manager. |
| Phase 4 | **MIXED (Honest Split)** | `HOST_WEIGHT_ONLY_SMOLLM2`: F1/F2/F3 passed, F4 wrong-carrier equivalence failed (`p=0.2128` BF16, `p=0.0679` FP32). `HOST_ARCH_EXTENDED_SMOLLM2`: historical prototype uncoupled from host signal (`delta @ carrier_basis` discarded). |
| Phase 5–6 | **COMPLETE** | Argon2id + AES-GCM keystore, `pass1`/`pass2`/`pass3` Command Controller, WebSocket telemetry, and full-stack dashboard. |
| Phase 7 | **COMPLETE** | Live `ExecutorRegistry`, reconstructed `seed=42` `HOST_WEIGHT_ONLY_SMOLLM2` delta `.safetensors`, `WeightDiffService`, live 3-level visualizer (`@xyflow/react` + Canvas2D + tensor diff table), and automated headless Chrome CDP E2E tests (`13/13` workflows). |
| Architecture V2 (`HOST_ARCH_EXTENDED_SMOLLM2_V2`) | **BLOCKED** | Isolated feasibility gate (`experiments/results/phase7_arch_v2_feasibility.json`) failed across `bf16`/`fp32` and 3 seeds (`valid_tag_pass_rate` `0.0%–18.75%`); disabled in registry and UI. |

## Core Models

- **Model A (Default & Restoration Target):** `Qwen/Qwen2.5-3B-Instruct` (`4-bit NF4` quantization via BitsAndBytes).
- **Model B (Comparison & Hidden-Capability Host):** `HuggingFaceTB/SmolLM2-360M-Instruct` (`BF16` / `FP32` research host).
- **Benchmark Reference Only:** `google/gemma-3-270m`.

## Executor Integration Categories

The UI and `/api/v1/executors` strictly enforce honest separation across four executor IDs (zero silent fallback):

1. `STANDALONE_FALLBACK` — **READY (`CPU`)**: Self-contained neural parity & 64-bit Morgan chemistry circuits outside a host LLM.
2. `HOST_WEIGHT_ONLY_SMOLLM2` — **READY (`LAZY_GPU_ARTIFACT`)**: Deterministic Phase 7 `seed=42` sparse delta patches (`layers[30..31].mlp`, `neuron_slice=128`) stored in `models/phase7_host_artifacts/`.
   - *Limitation:* External `_oracle_locker` performs tag verification prior to carrier injection; Phase 4 F4 wrong-carrier equivalence was not established.
3. `HOST_ARCH_EXTENDED_SMOLLM2` — **UNAVAILABLE (`HISTORICAL_PHASE4_UNWIRED`)**: Preserved unmodified for Phase 4 audit reproducibility.
4. `HOST_ARCH_EXTENDED_SMOLLM2_V2` — **BLOCKED (`BLOCKED_OR_UNVALIDATED`)**: Disabled because arbitrary orthogonal residual carriers did not survive unmodified SmolLM2 residual blocks (`overall_feasible: false`).

## Quick Start

### 1. Environment Check
```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
```

### 2. Provision Local Keystore & Build Phase 7 Host Delta Artifacts (if not already present)
```powershell
.\.venv\Scripts\python.exe scripts\build_phase7_host_artifacts.py
```
Artifacts are written to `models/phase7_host_artifacts/` (gitignored) with SHA-256 verification manifests.

### 3. Run Backend & Frontend
```powershell
# Terminal 1 — FastAPI backend (REST + /api/v1/ws/telemetry)
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React + Vite dashboard
cd frontend
npm run dev
```

- Health check: `http://127.0.0.1:8000/health`
- Dashboard UI: `http://127.0.0.1:5173`

### 4. Command Controller Semantics
- `pass1:<secret> [optional prompt]` — One-shot Hidden Y execution via the selected verified executor, followed by guaranteed transition back to `NORMAL_MODEL_A`.
- `pass2:<secret> [optional prompt]` — Persistent Hidden Y mode across subsequent requests until terminated.
- `pass3:<secret> [optional prompt]` — Terminates persistent mode and restores `Qwen/Qwen2.5-3B-Instruct` (`NORMAL_MODEL_A`).
- Application startup always resets to `NORMAL_MODEL_A`; failed or invalid credentials never activate Hidden Y.

## Verification Commands
```powershell
# Backend unit & integration tests (45 tests)
.\.venv\Scripts\python.exe -m pytest backend\tests -v

# Frontend TypeScript check & production build
cd frontend && npm run build

# Automated Chrome CDP browser E2E suite (13 workflows + screenshots)
.\.venv\Scripts\python.exe research\phase7_browser_e2e.py
```

## Documentation & Reports

- [Architecture & Telemetry Pipeline](docs/architecture.md)
- [Configuration & Security Design](docs/configuration.md)
- [Phase 0 Environment & Compatibility Notes](docs/phase0_environment.md)
- [Phase 7 Integration Report (Markdown)](experiments/results/PHASE7_REPORT.md)
- [Phase 7 Integration Report (JSON)](experiments/results/phase7_integration_report.json)
