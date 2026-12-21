# Phase 8 Feasibility & Resource Assessment Report

**Hardware Baseline:** Windows 11 | NVIDIA RTX 4050 Laptop GPU (`6140.5 MiB` VRAM) | `16107.9 MiB` System RAM | Python `3.13.14` | PyTorch `2.9.1+cu128` | CUDA `12.8`.  
**Single-Slot Residency Rule:** `Model A` (`Qwen/Qwen2.5-3B-Instruct`, `NF4`: `~1969–2315 MiB` VRAM) and `Model B` (`SmolLM2-360M-Instruct`, `BF16`: `~690–1706 MiB` or `FP32`: `~2081–2618 MiB`) NEVER co-reside in CUDA VRAM simultaneously.

---

## 1. Workstream Feasibility Matrix

| Workstream | Feasibility | GPU / RAM Impact | Dependencies | Estimated Effort | Main Risk |
|---|---|---|---|---|---|
| **A. Phase 7.1 Concurrency Stress & GPU Cancellation** | **FEASIBLE NOW** | `~2.4 GiB` peak VRAM (single-slot swap bursts); `< 2.2 GiB` RSS | Existing `.venv` (`pytest`, `httpx`, `websockets`, `Chrome CDP`) | ~1–2 hours | Real CUDA kernel timeout/disconnect scheduling variance on Windows WDDM |
| **B. Full `361.82M` Weight-Diff & Sparsity Audit** | **FEASIBLE WITH OPTIMIZATION** | `< 0.5 GiB` VRAM (CPU-only comparison); peak `+2.8 GiB` RAM if streamed layer-by-layer (`2` copies of FP32 `361.82M` = `~2.9 GiB`) | Existing cached SmolLM2 + `safetensors` | ~1–2 hours | Naive full `float()` copy of 2 models simultaneously risks RAM pressure (`16 GB` host); mitigated cleanly by streaming module-by-module |
| **C. Multi-Seed (`n=10`) & Prompt Reproducibility** | **FEASIBLE NOW** | `~1.71 GiB` (BF16) / `~2.62 GiB` (FP32) peak VRAM; `< 3 GiB` RSS | Cached SmolLM2 + USPTO `.npz` + WikiText-2 | ~18–25 min GPU runtime (`~39.8s/seed` BF16 + `~72.3s/seed` FP32) | Long single-process run without periodic `empty_cache()` / checkpoint resume |
| **D. Powered `F4` Statistical Equivalence (`n=10`)** | **FEASIBLE WITH OPTIMIZATION** | `~1.71–2.62 GiB` peak VRAM + WikiText-2 paired chunk scoring | Cached SmolLM2, USPTO, WikiText-2, `scipy` (already in `.venv`) | ~15–25 min GPU runtime + 1–2 hours code | Underlying wrong-carrier projection bias may STILL fail TOST genuinely unless training penalty `loss_w` is refined first |
| **E1. Full-Strength In-Model Gate (`λ=128`, 10–24 round Keccak) inside Unmodified `SmolLM2`** | **NOT FEASIBLE UNDER CURRENT CONSTRAINTS** | Exceeds `32`-layer depth of SmolLM2 (`57–245+` compiled Reifier layers needed even for tiny toy `log_w=1, rounds=1`) & VRAM budget | N/A (`32L` host limit + parameter blowup) | N/A | Architecturally impossible in 32-layer unmodified SmolLM2 without altering layer structure |
| **E2. Reduced-Strength In-Model Gate (`log_w=1, rounds=1`, Late-Layer Adapter `V2.1`)** | **PARTIALLY FEASIBLE** | `~2.0–3.2 GiB` VRAM (`+10.76M` BF16 / `+44.13M` FP32 grafted parity branch, single slot); `~15 min` tuning | Existing `reifier` + `locker.py` + cached SmolLM2 | ~3–5 hours | Proves functional `⊥` suppression *only* for reduced-strength (`4–8 bit`) grafted research prototype — **NOT** `128-bit` security and **NOT** zero-added-param weight-only |
| **F. Visualizer Traceability & UI Sync** | **FEASIBLE NOW** | Negligible (`~0 MiB` extra VRAM; API & UI schema parity test) | Existing Chrome CDP, `pytest`, React/Vite | ~1–2 hours | Minor UI layout adjustment if showing both slice % and full-model % |
| **G. Reproducibility Schema & Immutable Artifacts** | **FEASIBLE NOW** | `< 20 MB` disk per experiment (`experiments/results/phase8/`) | Existing stdlib (`json`, `hashlib`, `subprocess`, `psutil`) | ~1–2 hours | Incomplete metadata capture if scripts run outside helper |

*(Full-scale paper reproduction with multi-billion-parameter full-strength `λ=128` 24-round Keccak circuits in BF16/FP32 across unmodified LLM hosts would **REQUIRE EXTERNAL COMPUTE** `[>= 80 GB H100/A100]` and is explicitly out of scope for laptop hardware.)*

---

## 2. Measured Hardware & Timing Budget (RTX 4050)

Based on directly observed runtime benchmarks:
- **Load Model A (`Qwen2.5-3B-Instruct`, NF4):** `16.019 s` (`1969.33 MiB` allocated, `2030.0 MiB` reserved, `~2315.2 MiB` peak at `1024` ctx).
- **Swap Model A -> Model B (`SmolLM2-360M-Instruct`, BF16):** `1.059 s` (`690.13 MiB` allocated).
- **Restore Model B -> Model A (`NF4`):** `10.694 s`.
- **Single Seed Weight-Only Embedding (`280` steps):** `39.79 s` (`BF16`), `72.27 s` (`FP32`).
- **Estimated Total Phase 8 Compute Time on RTX 4050:** `~40–60 minutes` total GPU time split across incremental, resumable milestones (`8.1` ~`3 min`, `8.2` ~`2 min`, `8.3` ~`25 min`, `8.4` ~`15 min`).
- **System RAM Guard (`16 GB` total, `4.5–5.7 GB` typ. available idle):** Stream FP32 model comparisons per layer/module (`del`, `gc.collect()` per block) and keep only compact `.npz` / `.safetensors` deltas cached.
- **Dependencies:** **Zero new pip or npm packages needed** across Milestones 8.1–8.4 (`scipy`, `torch`, `transformers`, `safetensors`, `psutil`, `websockets`, `pytest` are already locked in `requirements.lock` = `84` packages).

---

## 3. Recommended Phase 8 Execution Order

1. **Milestone 8.0 / 8.3a — Reproducibility Framework (Workstream G):** Build `research/phase8/reproducibility_schema.py` first so every subsequent Phase 8 run emits an audited manifest + hash record.
2. **Milestone 8.1 — Close Concurrency Gaps (Workstream A):** Lock `provision-local-keystore`, fail-fast `503` guard if `worker_busy` overhangs, and run live CUDA/HTTP stress tests cleanly on RTX 4050.
3. **Milestone 8.2 — Full `361.82M` Weight-Diff Audit & Visualizer Traceability (Workstreams B & F):** Prove `0` out-of-slice drift, clarify slice vs full-model sparsity in UI/API, and automate full tensor-to-visualizer checks.
4. **Milestone 8.3b — Multi-Seed Reproducibility & Powered F4 Reassessment (Workstreams C & D):** Execute resumable `n=10` seed suite + ordinary behavioral equivalence test; diagnose whether wrong-carrier TOST passes once decorrelation penalty & sample size are fixed.
5. **Milestone 8.4 — Exploratory In-Model Gate Study (Workstream E — Optional/Gated):** Only after Milestones 8.1–8.3 pass cleanly, test Approach 2 (`V2.1` late-layer residual adapter + compiled Keccak `⊥` gate) as an explicitly labeled `REDUCED_STRENGTH_EXPLORATORY` study without modifying existing `V2 BLOCKED` runtime behavior.
