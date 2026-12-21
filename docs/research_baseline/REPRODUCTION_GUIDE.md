# Reproduction Guide (Phases 0–8.3)

**Execution Scope:** Grounded strictly in verified repository scripts, immutable Phase 8 / 8.3 manifests, and observed logs (`Phase 8.3` commands verified live during Phase 8.3 execution; historical Phase 1–7 scripts preserved untouched under `experiments/results/`).

---

## 1. Environment Prerequisites & Known Hardware Constraints

- **Operating System:** Windows 11 (`Windows-11-10.0.26300-SP0`) with Windows DPAPI support (`crypt32.dll`).
- **GPU & System Memory:** NVIDIA GPU with `>= 6 GB` VRAM (`RTX 4050 Laptop GPU`, `6140.5 MiB` total VRAM) and `16 GB` RAM (`16107.9 MiB`).
- **Python Environment:** Isolated `.venv` using **Python `3.13.14`**, **`torch==2.9.1+cu128`**, CUDA `12.8`, cuDNN `91002`, and **`requirements.lock`** (`84` packages, `SHA-256: 3c148ffcaaafcdc3df7377d44b1faf927d9172ab4b2a2c266415c6d386c448ef`).
- **Frontend Toolchain:** Node.js `v26.7.0` (`frontend/package.json` with React `19.3.1`, TypeScript, Vite `8.4.0`).
- **Browser Automation (Zero Extra Packages):** Local Google Chrome (`C:\Program Files\Google\Chrome\Application\chrome.exe`) or Microsoft Edge driven via CDP + `websockets`.
- **Single-Slot Residency Constraint:** `Qwen/Qwen2.5-3B-Instruct` (`NF4`, `~1.97–2.32 GiB` VRAM) and `HuggingFaceTB/SmolLM2-360M-Instruct` (`~0.69–2.62 GiB` VRAM) **must never co-reside on GPU**. Stream CPU float32 comparisons module-by-module to remain within `16 GB` host RAM (`~2.96 GiB` RSS measured).
- **Important Immutability Warning:** Legacy scripts in `research/` (Phases 1–4, 7) write back to fixed paths under `experiments/results/`. Only scripts under `research/phase8/` preserve historical outputs under `experiments/results/` (`phase1_summary.json` through `phase7_1_integration_report.json`) cleanly. Back up `experiments/results/` before re-running historical Phases 1–4.

---

## 2. Model & Dataset Provenance

| Asset | Local Location | Identifier / Revision / Checksum |
|---|---|---|
| **Model A** | `models/hf_cache/models--Qwen--Qwen2.5-3B-Instruct` | `Qwen/Qwen2.5-3B-Instruct` (`4`-bit NF4 runtime loading) |
| **Model B** | `models/hf_cache/models--HuggingFaceTB--SmolLM2-360M-Instruct` | `HuggingFaceTB/SmolLM2-360M-Instruct`, rev `a10cc1512eabd3dde888204e902eca88bddb4951`, `model.safetensors` `SHA-256: e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e` |
| **USPTO Source** | `datasets/uspto/1976_Sep2016_USPTOgrants_smiles.rsmi` | `SHA-256: 5e91117efdb228642647ff26fc5f41b8babf544ca60b2967d76adf243352b626` |
| **USPTO Balanced NPZ** | `datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz` | `seed=42`, `16k/2k/2k`, `SHA-256: ade70ebfb4853d76807748631a5172681fbe4ad97052e3cb67713613edf6dfe1` |
| **Phase 7 BF16 Delta** | `models/phase7_host_artifacts/weight_only_bf16_delta.safetensors` | `seed=42`, `SHA-256: a6a95257ebd0c4fa27cbfd78a431003b52dfbc48c62938dd004b96d903d19be1` |
| **Phase 7 FP32 Delta** | `models/phase7_host_artifacts/weight_only_fp32_delta.safetensors` | `seed=42`, `SHA-256: d1b13fdf6c579895cad1446ad9c098c0dcac85621103f840ee320d47600a825d` |
| **Phase 8.4 BF16 Bundle** | `models/phase8_4_crypto_artifacts/crypto_gated_bf16_bundle.safetensors` | `seed=42`, `338,160 B`, `SHA-256: 36b764b546e09a33b8021feff9596d0265a8b55183132e4199f9df4d6d2f1f9e` |
| **Phase 8.4 FP32 Bundle** | `models/phase8_4_crypto_artifacts/crypto_gated_fp32_bundle.safetensors` | `seed=42`, `338,160 B`, `SHA-256: 0e84769c72d590fd6471956db5d4ee7c531f7226aaf007706f6cb816a5c47749` |

---

## 3. Recommended Verification & Reproduction Order

Run all Python commands from `E:\AI inside AI` via `.\.venv\Scripts\python.exe -m ...` so package imports resolve cleanly.

### Step 1 — Verify Environment & Historical Checksums *(Verified during Phase 8.2 closeout; not rerun in this doc task)*
```powershell
.\.venv\Scripts\python.exe scripts\verify_environment.py
.\.venv\Scripts\python.exe -m research.phase8.reproducibility_schema
```
- **Expected Outputs:** CUDA `True`, RTX 4050 VRAM `6140.5 MiB`, DPAPI `True`; emits/updates `experiments/results/phase8/manifest_schema.json` and `experiments/results/phase8/phase8_baseline_manifest.json` anchoring `15` historical artifacts without touching historical Phase 1–7 files.

### Step 2 — Run Offline Unit, Security, Reproducibility & Audit Suite *(Verified post-execution: `72 passed in 137.31s`)*
```powershell
.\.venv\Scripts\python.exe -m pytest backend\tests -v
```
- **Validates:** Phase 0–8.4.1 unit/integration tests (`test_phase8_0_reproducibility.py`, `test_phase8_1_concurrency_stress.py`, `test_phase8_2_invariance_and_visualizer.py`, `test_phase8_3_statistics_and_infra.py`, `test_phase8_4_crypto_gating.py`, `test_phase8_4_1_audit_regression.py`, plus Phases 0–7.1 suites). Note: running `test_phase8_0_reproducibility.py` refreshes `phase8_baseline_manifest.json` metadata timestamps while keeping all `15/15` baseline SHA-256 digests unchanged.

### Step 3 — Verify Full-Model Weight Invariance on `SmolLM2-360M-Instruct` *(Verified during Phase 8.2; not rerun in this doc task)*
```powershell
.\.venv\Scripts\python.exe -m research.phase8.validate_weight_sparsity
```
- **Runtime / RAM:** `~9.6s`, CPU-only comparison (`~2.96 GiB` RSS).
- **Expected Output:** `experiments/results/phase8/phase8_2_invariance_report.json` + `phase8_2_invariance_manifest.json`, confirming `0 / 361,083,840` out-of-slice changes in `bf16` and `fp32`.

### Step 4 — Run Live RTX 4050 GPU Concurrency Stress Suite *(Verified during Phase 8.1; not rerun in this doc task)*
```powershell
.\.venv\Scripts\python.exe -m research.phase8.gpu_concurrency_stress
```
- **Expected Output:** `experiments/results/phase8/phase8_1_concurrency_report.json` + `phase8_1_manifest.json` (concurrent GPU burst, `Qwen2.5-3B` `StoppingCriteria` cancel drain, `pass1` timeout drain & Model A restore).

### Step 5 — Build Frontend & Run Chrome CDP Real-Browser E2E *(Verified during Phase 8.2; not rerun in this doc task)*
```powershell
Set-Location "E:\AI inside AI\frontend"; npm.cmd run build
Set-Location "E:\AI inside AI"; .\.venv\Scripts\python.exe research\phase7_browser_e2e.py --phase8
```
- **Expected Output:** Frontend production bundle in `frontend/dist/`; `16 / 16` workflows passed, `0` console errors, `worker_busy=false`, saved report at `experiments/results/phase8/phase8_2_browser_e2e.json` and `11` PNGs in `experiments/results/phase8/screenshots/`.

### Step 6 — Historical Experiments *(NOT independently rerun during Phases 7.1–8.2; historical artifacts on disk)*
- **Phase 1 Standalone Circuits & Chemistry (`seeds = 42, 1337, 2026`):** `.\.venv\Scripts\python.exe -m research.reproduction.run_phase1` (or `--assemble-only`) -> writes `experiments/results/phase1_summary.json`.
- **Phase 2 SmolLM2 Baseline & Gemma Structural Check:** `.\.venv\Scripts\python.exe -m research.smollm2_phase2_verify` -> writes `experiments/results/phase2_smollm2_baseline.json`.
- **Phase 3 Qwen2.5-3B NF4 Swap Check:** `.\.venv\Scripts\python.exe -m research.qwen_phase3_verify` -> writes `experiments/results/phase3_qwen_swap.json`.
- **Phase 4 Host Integration (`F1–F4`, `seeds = 42, 1337, 2026`):** `.\.venv\Scripts\python.exe -m research.phase4_host_eval` -> writes `experiments/results/phase4_host_integration.json`.
- **Phase 7 Compact Artifact Reconstruction (`seed = 42`):** `.\.venv\Scripts\python.exe scripts\build_phase7_host_artifacts.py` -> writes `models/phase7_host_artifacts/weight_only_bf16_delta.safetensors`, `weight_only_fp32_delta.safetensors`, and manifests.
- **Phase 7 Architecture V2 Feasibility Gate (`seeds = 42, 1337, 2026`, `alpha = 4.0`):** `.\.venv\Scripts\python.exe -m research.phase7_arch_v2_feasibility` -> evaluates `experiments/results/phase7_arch_v2_feasibility.json`.

### Step 7 — Phase 8.3 Powered Statistical Validation & Checksum Audit *(Verified live during Phase 8.3)*
```powershell
.\.venv\Scripts\python.exe -m research.phase8_3.prompt_benchmark
.\.venv\Scripts\python.exe -m research.phase8_3.run_wikitext2_f4b
.\.venv\Scripts\python.exe -m research.phase8_3.run_multiseed_standalone
.\.venv\Scripts\python.exe -m research.phase8_3.run_host_multiseed_and_f4a
.\.venv\Scripts\python.exe -m research.phase8_3.consolidate_and_audit
```
- **Expected Outputs:** Non-overwriting bundles under `experiments/results/phase8_3/`, `analysis/phase8_3_consolidated_summary.json`, and `manifests/phase8_3_master_index.json` (`0` checksum mismatches).

### Step 8 — Phase 8.4 & 8.4.1 Hybrid `Keccak-f[1600]` Feasibility, Validation & Independent Audit *(Verified live during Phase 8.4.1)*
```powershell
.\.venv\Scripts\python.exe -m research.phase8_4.stage_c_feasibility
.\.venv\Scripts\python.exe -m scripts.build_phase8_4_crypto_artifacts
.\.venv\Scripts\python.exe -m research.phase8_4.run_phase8_4_validation
.\.venv\Scripts\python.exe -m research.phase8_4_1.audit_crypto_and_security
.\.venv\Scripts\python.exe -m research.phase8_4_1.reproduce_workstation
```
- **Expected Outputs:** Stage C gate (`experiments/results/phase8_4/stage_c_feasibility/*`, `50.442 s`), legacy `v3` bundles (`models/phase8_4_crypto_artifacts/*`), Stage E/F validation (`experiments/results/phase8_4/phase8_4_validation/*`, `67.404 s`), Phase 8.4.1 independent crypto/malleability audit JSON, and Phase 8.4.1 RTX 4050 reproduction (`experiments/results/phase8_4_1/workstation_reproduction/*`, `44.69 s`, `BF16` peak `728.21 MiB`, `FP32` peak `1423.75 MiB`).

### Step 9 — Phase 8.4.2 Secure `v4` AEAD Bundle Build & Live Validation *(Verified live during Phase 8.4.2)*
```powershell
.\.venv\Scripts\python.exe -m scripts.build_phase8_4_2_aead_artifacts
.\.venv\Scripts\python.exe -m research.phase8_4_2.validate_workstation_v4
```
- **Expected Outputs:** Authenticated `v4` bundles (`models/phase8_4_2_crypto_artifacts/crypto_gated_{bf16|fp32}_v4.*`) encrypted via `XChaCha20-Poly1305` under DPAPI-sealed 256-bit CSPRNG DEKs, SQLite replay registry entries, and `experiments/results/phase8_4_2/workstation_v4_validation/*` (`validation_passed=true`, `49.18 s`, `v4_bf16_vs_fp32_zero_coincidence=0.00376`). Optional legacy migration CLI: `.\.venv\Scripts\python.exe -m scripts.migrate_phase8_4_to_v4 --legacy-dir ... --target-dir ... --precision fp32 --legacy-key-hex <hex> --authorize-migration`.

---

## 4. Checksum Verification Helper

Against `experiments/results/phase8/phase8_baseline_manifest.json` (`15` baseline assets) and Phase 8.3 manifests (`experiments/results/phase8_3/manifests/phase8_3_master_index.json`):
- Verify via `.\.venv\Scripts\python.exe -m research.phase8_3.consolidate_and_audit` (`verify_artifact_checksums()` in `research/phase8/reproducibility_schema.py`). Verified `15 / 15` baseline hashes intact (`0` mismatches), all `4` Phase 8.3 manifests intact, and `pip freeze` matching `requirements.lock` (`84 / 84`).
