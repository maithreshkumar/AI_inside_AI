# Architecture Extraction Engine (`arch_v1`)

Implemented in [`backend/app/services/architecture_extractor.py`](file:///E:/AI%20inside%20AI/backend/app/services/architecture_extractor.py) and exposed via [`backend/app/api/architecture.py`](file:///E:/AI%20inside%20AI/backend/app/api/architecture.py).

## 1. Zero-Fabrication Inspection Strategy

- **Static Cache Path (`0` VRAM):** Reads Hugging Face `config.json` and `.safetensors` shard headers via `safetensors.safe_open(..., device="cpu")` without loading weight tensors into RAM or CUDA VRAM.
- **Resident Live Path:** When a model is loaded in `TransformersModelLoader`, attaches live shape/dtype metadata and bounded scalar slices (`detach()[target_neuron, src_offset:src_end]`) only for unquantized modules matching `detail["model_id"]`.
- **Honest Weight Availability Contracts:**
  - `VERIFIED_LIVE_WEIGHT_SLICE` — exact unquantized scalar weights read from resident PyTorch tensor.
  - `QUANTIZED_NF4_PACKED_SUMMARY_ONLY` — model uses 4-bit NF4 packed storage (`Qwen/Qwen2.5-3B-Instruct`).
  - `UNAVAILABLE_MODEL_NOT_RESIDENT` — requested model is not currently loaded in GPU/CPU slot.

## 2. Extracted Architectural Dimensions (`arch_v1`)

| Model | Layers | Hidden Dim | FFN Intermediate | Attention Heads | KV Heads | Vocab Size | Tied Embeddings | Total Logical Neurons | Unique Parameters |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `Qwen/Qwen2.5-3B-Instruct` | `36` | `2048` | `11008` | `16` | `2` | `151,936` | `true` | `1,335,680` | Exact safetensors sum (`lm_head` tied once) |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | `32` | `960` | `2560` | `15` | `5` | `49,152` | `true` | `388,992` | Exact safetensors sum (`lm_head` tied once) |

## 3. Granular Component Hooks

[`HookCollector.attach_granular_components()`](file:///E:/AI%20inside%20AI/backend/app/models/hooks.py) instruments:
`embed_tokens`, `input_layernorm`, `q_proj`, `k_proj`, `v_proj`, `o_proj`, `self_attn`, `post_attention_layernorm`, `gate_proj`, `up_proj`, `down_proj`, `mlp`, `norm`, and `lm_head`, recording `l2_norm`, `mean`, `std`, `max_abs`, `sparsity_pct`, and last-token sampled activations per module.
