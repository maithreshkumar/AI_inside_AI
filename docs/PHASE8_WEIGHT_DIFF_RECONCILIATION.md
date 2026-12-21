# Phase 8.2 — Weight-Diff Denominator & Historical FP32 Count Reconciliation

**Source Implementation:** [weight_diff_service.py](file:///e:/AI%20inside%20AI/backend/app/services/weight_diff_service.py)  
**Frontend Presentation:** [VisualizerPage.tsx](file:///e:/AI%20inside%20AI/frontend/src/pages/VisualizerPage.tsx)  
**Machine Verification:** [phase8_2_invariance_report.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_2_invariance_report.json)

---

## 1. Issue 1: Slice Percentage vs. Full-Model Percentage Confusion

### Prior Ambiguity
Previously, `/api/v1/visualizer/weight-differences` and Level 3 UI cards displayed:
- `total_changed_params / total_compared_params` (`pct_changed`), where `total_compared_params = 737,280` (only the compact `128`-neuron slice in layers 30–31 saved in `weight_only_{bf16,fp32}_delta.safetensors`), yielding `98.9802%`.
- Readers mistook `98.9802%` for "98.98% of SmolLM2 weights changed", contradicting Phase 4 sparsity expectations (~`0.20%` of the full model).

### Phase 8.2 Resolution
1. **Explicit Dual Denominators in Backend API & Schema:**
   `aggregate_weight_diff_entries()` in [weight_diff_service.py](file:///e:/AI%20inside%20AI/backend/app/services/weight_diff_service.py) now returns distinct fields:
   - `target_slice_params`: `737,280` (the 128-neuron subspace per modified layer)
   - `slice_pct_changed`: `98.9802%` (`bf16`) / `99.9999%` (`fp32`)
   - `total_model_params`: `361,821,120`
   - `full_model_pct_changed`: **`0.201691%`** (`bf16`) / **`0.203769%`** (`fp32`)
   - `out_of_slice_params`: `361,083,840`
   - `out_of_slice_changed_params`: **`0`**
   - `full_model_invariance_verified`: `true` (only when artifact SHA-256 matches `phase8_2_invariance_report.json`)
   - `precision_conversion_zeros`: `7,519` (`bf16`) / `0` (`fp32`)
2. **Explicit Level 3 UI Rendering:**
   [VisualizerPage.tsx](file:///e:/AI%20inside%20AI/frontend/src/pages/VisualizerPage.tsx) now labels these metrics separately so they cannot be conflated:
   - `Target Slice Changed (128n/L)` -> `729,761 / 737,280 (98.9802% of slice)`
   - `Full Model Changed / Out-of-Slice` -> `0.201691% of 361,821,120 | Out-of-slice: 0 changed (VERIFIED)`
   - `L2 / Max |ΔW| / Slice Precision Zeros` -> shows exact count of `bfloat16` grid-rounding zeros (`7,519`).

---

## 2. Issue 2: Historical `phase7_integration_report.json` FP32 Discrepancy (`729,759` vs `737,279`)

Historical non-overwritten artifact [phase7_integration_report.json](file:///e:/AI%20inside%20AI/experiments/results/phase7_integration_report.json) stays unmodified per Phase 8 immutability rules, while this reconciliation documents the exact finding:

| Artifact / Run | Recorded / Measured Changed Slice Params (`|ΔW| > 1e-7`) | Exact Non-Zero (`|ΔW| > 0`) | Difference vs Actual |
|---|---:|---:|---:|
| Historical `phase7_integration_report.json` (FP32 field) | `729,759` | — | `-7,520` params |
| Direct recalculation on `weight_only_fp32_delta.safetensors` & full FP32 SmolLM2 (`Phase 8.2`) | **`737,279`** (`99.9999%` of slice) | **`737,280`** (`100.0%` of slice) | `0` (ground truth) |

- **Root cause:** In `weight_only_fp32_delta.safetensors` (SHA-256 `d1b13fdf6c579895cad1446ad9c098c0dcac85621103f840ee320d47600a825d`), `737,279` of `737,280` in-slice parameters exceed `1e-7` (`1` parameter in `model.layers.31.mlp.down_proj.weight` has `0 < |ΔW| <= 1e-7`), and all `737,280` are non-zero (`0` exact zeros).
- **Historical `BF16` count (`729,761`) is exact:** Recalculation on `weight_only_bf16_delta.safetensors` confirms `729,761` parameters exceed `1e-7` (`7,519` round to exact `0` in `bfloat16` precision).
