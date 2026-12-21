# Neural Visualizer B — Full-Detail GPU Attempt (`neural-visualizer-full/` on Port `5175`)

## 1. Objective & Rendering Architecture

[`neural-visualizer-full/`](file:///E:/AI%20inside%20AI/neural-visualizer-full/src/App.tsx) is an independent full-detail WebGL2 visualization experiment built side by side with [Visualizer A](file:///E:/AI%20inside%20AI/docs/ui_redesign/NEURAL_VISUALIZER_A.md) so the user can directly evaluate hierarchical progressive inspection versus GPU-accelerated full-network rendering.

## 2. Core Capabilities Implemented

- **Hardware Capability & Memory Detection ([`gpuCapabilities.ts`](file:///E:/AI%20inside%20AI/neural-visualizer-full/src/gpuCapabilities.ts)):**
  - Probes `navigator.gpu.requestAdapter({ powerPreference: "high-performance" })` for WebGPU readiness and initializes a WebGL2 probe context (`WEBGL_debug_renderer_info`) to capture exact GPU renderer string, vendor, `MAX_TEXTURE_SIZE`, `MAX_VERTEX_ATTRIBS`, and `MAX_ELEMENTS_VERTICES`.
  - Falls back cleanly to sampled Canvas2D rendering if WebGL2 cannot be acquired, explicitly switching state to `PARTIAL_OVERFLOW`.
- **WebGL2 Instanced Neuron Rendering ([`WebGLFullDetailRenderer.tsx`](file:///E:/AI%20inside%20AI/neural-visualizer-full/src/components/WebGLFullDetailRenderer.tsx)):**
  - Attempts simultaneous rendering of **100% of logical neurons** (`388,992` for `SmolLM2-360M-Instruct` and `1,335,680` for `Qwen/Qwen2.5-3B-Instruct`) via `gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, uploadedNeurons)` with antialiased SDF circular fragment shading.
  - Uploads neuron buffers progressively in bounded `140,000`-instance `requestAnimationFrame` batches with live progress percentage, cooperative **Cancel Render**, and **Re-render Full Scene** reset.
  - Adjusts neuron luminance using real captured `HookCollector` L2 activation norms for active models while dimming inactive models.
- **Explicit Accounting (`Represented` vs `Rendered` vs `Deferred`):**
  - Displays live counters for `Neurons Represented`, `Neurons Rendered`, `Neurons Deferred`, `Connections Rendered` (`gl.LINES` within adjustable GPU vertex budget), `Connections Deferred`, `GPU Vertex Buffer (MiB)`, live `FPS`, and `JS Heap (MB)`.
- **Spatial Picking & Context-Loss Handling:**
  - Drag to pan, wheel to zoom, click any dense cluster to invert camera coordinates in `O(1)` across layout slots, resolve `(layerIndex, componentId, neuronIndex)`, and query `/api/v1/architecture/{model_key}/layers/{layer_idx}/connections?...&include_weights=true`.
  - Handles `webglcontextlost` and `webglcontextrestored` events without freezing or silently dropping errors.
