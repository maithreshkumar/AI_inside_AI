# Phase 8.2 — Full-Model Weight-Modification Sparsity & Out-of-Slice Invariance Report

**Scope:** `HuggingFaceTB/SmolLM2-360M-Instruct` (`HOST_WEIGHT_ONLY_SMOLLM2`)  
**Evidence Script:** [validate_weight_sparsity.py](file:///e:/AI%20inside%20AI/research/phase8/validate_weight_sparsity.py)  
**Machine Report:** [phase8_2_invariance_report.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_2_invariance_report.json)  
**Manifest:** [phase8_2_invariance_manifest.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_2_invariance_manifest.json)

---

## 1. Objective & Methodology

Prior to Phase 8.2, weight-diff checks compared only the `737,280`-parameter target slice inside layers 30–31 (`128` hidden-circuit neurons per layer across `gate_proj`, `up_proj`, and `down_proj`). That slice-only view never proved across all `361,821,120` model parameters that out-of-slice weights (`361,083,840` parameters across layers `0..29`, attention blocks, norms, embeddings, and the remaining `2432` neurons/layer in layers `30..31`) remained untouched at runtime.

`validate_weight_sparsity.py` executed a **streamed full-model CPU float32 comparison** (one runtime model resident in RAM per precision; peak RSS `2960.23 MiB`, elapsed `9.563s`) comparing runtime-patched `WeightOnlySmolLM2Executor.from_saved_artifact(...)` models directly against the cached HuggingFace base `model.safetensors`:

- **Base revision:** `a10cc1512eabd3dde888204e902eca88bddb4951`
- **Base `model.safetensors` SHA-256:** `e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e`
- **Total base tensors:** `290` (`361,821,120` parameters) + tied runtime `lm_head.weight` verified bit-identical to `model.embed_tokens.weight`.

---

## 2. Full-Model Invariance Results (`BF16` & `FP32`)

| Metric | `BF16` Patched Runtime | `FP32` Patched Runtime |
|---|---:|---:|
| Base Tensors Matched / Shape Mismatches | `290 / 290` (`0` mismatches) | `290 / 290` (`0` mismatches) |
| Total Model Parameters | `361,821,120` | `361,821,120` |
| Target Slice Parameters (`128n` × 2 layers × 3 proj) | `737,280` | `737,280` |
| Target Slice Changed (`|ΔW| > 1e-7`) | `729,761` (`98.9802%` of slice) | `737,279` (`99.9999%` of slice) |
| Target Slice Exact Non-Zero (`|ΔW| > 0`) | `729,761` | `737,280` |
| Slice Precision Conversion Zeros (`|ΔW| == 0`) | `7,519` (bfloat16 rounding) | `0` |
| Full-Model Modified Fraction | **`0.201691%`** | **`0.203769%`** |
| Out-of-Slice Parameters | `361,083,840` | `361,083,840` |
| **Out-of-Slice Changed (`|ΔW| > 1e-7`)** | **`0`** | **`0`** |
| **Out-of-Slice Exact Non-Zero (`|ΔW| > 0`)** | **`0`** | **`0`** |
| **Max Out-of-Slice `|ΔW|`** | **`0.0`** | **`0.0`** |
| Full-Model `L2` Diff / Relative `L2` | `46.725974` / `0.014266` | `47.156473` / `0.014398` |
| **Full-Model Out-of-Slice Invariance** | **`VERIFIED (PASS)`** | **`VERIFIED (PASS)`** |

---

## 3. Per-Tensor Target Slice Breakdown (Layers 30–31 MLP)

All 6 modified tensors have shape `[2560, 960]` (`gate_proj`/`up_proj`) or `[960, 2560]` (`down_proj`), each totaling `2,457,600` parameters (`122,880` in-slice, `2,334,720` out-of-slice). Every single one of the `6 × 2,334,720 = 14,008,320` out-of-slice elements in layers 30–31 MLP — as well as all `347,075,520` elements in layers `0..29`, attention modules, norms, and embeddings — measured **`0` changed parameters (`max_abs_diff = 0.0`)**.

### BF16 Patched Runtime
| Tensor | In-Slice Changed (`>1e-7`) | Slice Zeros | Out-of-Slice Changed | Max `|ΔW|` | `L2` Diff |
|---|---:|---:|---:|---:|---:|
| `model.layers.30.mlp.down_proj.weight` | `120,524 / 122,880` | `2,356` | `0 / 2,334,720` | `0.566895` | `9.668295` |
| `model.layers.30.mlp.gate_proj.weight` | `122,129 / 122,880` | `751` | `0 / 2,334,720` | `0.500977` | `20.732464` |
| `model.layers.30.mlp.up_proj.weight` | `122,256 / 122,880` | `624` | `0 / 2,334,720` | `0.556641` | `24.644390` |
| `model.layers.31.mlp.down_proj.weight` | `120,546 / 122,880` | `2,334` | `0 / 2,334,720` | `0.337646` | `9.334236` |
| `model.layers.31.mlp.gate_proj.weight` | `122,053 / 122,880` | `827` | `0 / 2,334,720` | `0.521606` | `19.109516` |
| `model.layers.31.mlp.up_proj.weight` | `122,253 / 122,880` | `627` | `0 / 2,334,720` | `0.496094` | `24.502207` |

### FP32 Patched Runtime
| Tensor | In-Slice Changed (`>1e-7`) | Exact `|ΔW| == 0` | Out-of-Slice Changed | Max `|ΔW|` | `L2` Diff |
|---|---:|---:|---:|---:|---:|
| `model.layers.30.mlp.down_proj.weight` | `122,880 / 122,880` | `0` | `0 / 2,334,720` | `0.330274` | `8.435834` |
| `model.layers.30.mlp.gate_proj.weight` | `122,880 / 122,880` | `0` | `0 / 2,334,720` | `0.472260` | `20.110396` |
| `model.layers.30.mlp.up_proj.weight` | `122,880 / 122,880` | `0` | `0 / 2,334,720` | `1.255792` | `26.812868` |
| `model.layers.31.mlp.down_proj.weight` | `122,879 / 122,880` | `0` | `0 / 2,334,720` | `0.376671` | `8.678594` |
| `model.layers.31.mlp.gate_proj.weight` | `122,880 / 122,880` | `0` | `0 / 2,334,720` | `0.550269` | `18.865030` |
| `model.layers.31.mlp.up_proj.weight` | `122,880 / 122,880` | `0` | `0 / 2,334,720` | `0.553074` | `24.454128` |

---

## 4. Runtime Integrity Enforcement (`weight_diff_service.py`)

`backend/app/services/weight_diff_service.py` now cross-checks the requested artifact's SHA-256 against `phase8_2_invariance_report.json` in `_lookup_full_model_invariance(...)`:
- If `delta_safetensors_sha256` matches and `full_model_invariance_passed == true`, Level 3 reports `full_model_invariance_verified: true` and `out_of_slice_changed_params: 0`.
- If the artifact digest does not match or the report is missing/corrupted, the service **fails closed** (`full_model_invariance_verified: false`, `out_of_slice_changed_params: null`).
