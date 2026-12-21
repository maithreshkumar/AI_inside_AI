# Neural Visualizer A — Scalable Hierarchical Visualizer (`neural-visualizer-scalable/` on Port `5174`)

## 1. Design Philosophy & Interactive Architecture

[`neural-visualizer-scalable/`](file:///E:/AI%20inside%20AI/neural-visualizer-scalable/src/App.tsx) implements progressive hierarchical drill-down so users always see 100% of the model pipeline smoothly while lazily paginating individual neurons and weights without browser lag:

1. **Level 0 — Complete Model Pipeline SVG:**
   - Displays `embed_tokens` -> **all `36` decoder blocks** (`Qwen2.5-3B-Instruct`) or **all `32` decoder blocks** (`SmolLM2-360M-Instruct`) -> `model.norm` -> `lm_head` (plus the `Keccak-f[1600]` crypto gate node when active on Model B).
   - Active runtime model card glows cleanly; inactive model card is visually dimmed (`opacity: 0.42`) unless manually focused (`Follow active runtime` toggle).
2. **Level 1 — Expanded Decoder Block View:**
   - Clicking any block (`L0`–`L35` / `L31`) opens [`ScalableDiagram.tsx`](file:///E:/AI%20inside%20AI/neural-visualizer-scalable/src/components/ScalableDiagram.tsx) showing all 9 real PyTorch components in exact execution dataflow order:
     - `input_layernorm`
     - `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`
     - `post_attention_layernorm`
     - `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`
3. **Level 2 — Paginated Neurons & Exact Weight Inspection:**
   - Selecting any component queries `/api/v1/architecture/{model_key}/layers/{layer_idx}/neurons` (`limit <= 256`) and plots interactive clickable neurons.
   - Clicking any neuron queries `/api/v1/architecture/{model_key}/layers/{layer_idx}/connections?...&include_weights=true`, rendering fan-in connection edges and live scalar weight slices (`VERIFIED_LIVE_WEIGHT_SLICE` when unquantized & resident; `QUANTIZED_NF4_PACKED_SUMMARY_ONLY` or `UNAVAILABLE_MODEL_NOT_RESIDENT` otherwise).

## 2. Live WebSocket Telemetry Sync

Subscribes to `/api/v1/ws/telemetry` (`1.5s` cadence) and automatically updates active/dimmed status, execution stage (`idle`, `generating`, `verifying_crypto_gate`, `restoring_model_a`), transition history, and VRAM usage whenever the Chat App swaps between `Qwen2.5-3B-Instruct` and `SmolLM2-360M-Instruct`.
