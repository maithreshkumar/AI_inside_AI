# Phase 8.2 — End-to-End Visualizer Data Traceability & Browser Validation

**Automated Pytest Suite:** [test_phase8_2_invariance_and_visualizer.py](file:///e:/AI%20inside%20AI/backend/tests/test_phase8_2_invariance_and_visualizer.py)  
**Machine Validation Report:** [phase8_2_visualizer_validation.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_2_visualizer_validation.json)  
**Manifest:** [phase8_2_visualizer_manifest.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_2_visualizer_manifest.json)  
**Browser E2E Script & Results:** [phase7_browser_e2e.py](file:///e:/AI%20inside%20AI/research/phase7_browser_e2e.py) (`--phase8`) -> [phase8_2_browser_e2e.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_2_browser_e2e.json)

---

## 1. End-to-End Traceability Chain Verified

1. **Cached HuggingFace `config.json` -> `/api/v1/visualizer/architecture`:**
   - Verified `AutoConfig.from_pretrained(..., cache_dir="models/hf_cache", local_files_only=True)` against `build_architecture_catalog(...)`:
     - `Qwen/Qwen2.5-3B-Instruct`: `36` layers, `hidden_size=2048`, `intermediate_size=11008`, `16` attention heads, `2` KV heads, `head_dim=128`.
     - `HuggingFaceTB/SmolLM2-360M-Instruct`: `32` layers, `hidden_size=960`, `intermediate_size=2560`, `15` attention heads, `5` KV heads, `head_dim=64`, `361,821,120` parameters.

2. **Real PyTorch CPU Forward Pass -> `HookCollector` -> `build_visualizer_snapshot`:**
   - Loaded cached `HuggingFaceTB/SmolLM2-360M-Instruct` (`bfloat16`), attached `HookCollector(max_sampled_neurons=32)` across `129` transformer submodules (`4` per block × `32` blocks + `model.norm`), and executed `input_ids=[[1, 2, 3, 4]]`.
   - Captured `model.norm` shape `[1, 4, 960]` and `l2_norm=128.008911`, matching `torch.linalg.vector_norm(outputs.hidden_states[-1].float())` (`128.008911`).
   - Verified Level 1 (`32` blocks, only `block_30` and `block_31` marked modified, matching `self_attn`/`mlp`/`input_layernorm` L2 norms), Level 2 (`32` heatmap layers), and Level 3 (`layers 0..29` = `FROZEN_UNMODIFIED (verified gradient-masked)` with `0.0` delta; `layers 30..31` = `VERIFIED_MODIFIED` across `gate_proj`, `up_proj`, `down_proj`).

3. **SHA-256 Fail-Closed Invariance Gate -> `WeightDiffService` -> HTTP API:**
   - `GET /api/v1/visualizer/weight-differences?category=HOST_WEIGHT_ONLY_SMOLLM2&precision=bf16&source=saved_artifact` returned `200 OK` with `target_slice_params=737280`, `total_changed_params=729761`, `slice_pct_changed=98.9802`, `full_model_pct_changed=0.201691`, `out_of_slice_changed_params=0`, and `full_model_invariance_verified=true`.
   - Verified `_lookup_full_model_invariance()` returns `verified=False` and `out_of_slice_changed_params=None` when given a non-matching SHA-256 or corrupted invariance JSON.

---

## 2. Live Headless Chrome CDP E2E Verification (`--phase8`)

- **Browser:** `C:\Program Files\Google\Chrome\Application\chrome.exe`
- **Routes checked (direct load & SPA reload):** `/`, `/visualizer (idle+refresh)`, `/chat`, `/hidden-capability`, `/architecture`, `/experiments`, `/results`.
- **Console errors:** `[]` (`0` errors)
- **Unexpected network failures:** `[]` (`0` unexpected failures; only the intentional invalid-credential test `401` observed)
- **Post-run concurrency check (`/api/v1/system/status`):** `runtime.worker_busy == false`, `runtime.worker_draining == false`.
- **Visual UI Inspection Highlights ([screenshots/](file:///e:/AI%20inside%20AI/experiments/results/phase8/screenshots/)):**
  - [02c_visualizer_pass1_model_b_preserved.png](file:///e:/AI%20inside%20AI/experiments/results/phase8/screenshots/02c_visualizer_pass1_model_b_preserved.png): Shows `VERIFIED_LIVE_PATCHED_DIFF`, `LIVE_HOOKS_MATCHING_ORIGIN`, `729,761 / 737,280 (98.9802% of slice)`, and `0.201691% of 361,821,120 | Out-of-slice: 0 changed (VERIFIED)` immediately after `pass1` restored Model A.
  - [03_visualizer_live_smollm2_diff.png](file:///e:/AI%20inside%20AI/experiments/results/phase8/screenshots/03_visualizer_live_smollm2_diff.png) & [03b_visualizer_level2_level3.png](file:///e:/AI%20inside%20AI/experiments/results/phase8/screenshots/03b_visualizer_level2_level3.png): Confirm `WS: connected`, Block 30 selection highlighting, real attention/SwiGLU MLP activation heatmaps, and Level 3 `364909/368640` Block 30 delta readout (`L2=33.624936`, `max 0.566895`).
