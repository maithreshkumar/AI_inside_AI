# GPU Rendering Feasibility & Budget Accounting

## 1. Per-Neuron & Per-Edge GPU Buffer Footprint

In [`WebGLFullDetailRenderer.tsx`](file:///E:/AI%20inside%20AI/neural-visualizer-full/src/components/WebGLFullDetailRenderer.tsx):

- **Neuron instance layout:** `6` `float32` attributes (`x, y, radiusPx, r, g, b`) = `24 bytes` per logical neuron:
  - `SmolLM2-360M-Instruct` (`388,992` logical neurons): `9,335,808 bytes` (~`8.90 MiB`).
  - `Qwen/Qwen2.5-3B-Instruct` (`1,335,680` logical neurons): `32,056,320 bytes` (~`30.57 MiB`).
- **Dense connection line layout:** `2` vertices × `5` `float32` attributes (`x, y, r, g, b`) = `40 bytes` per drawn edge.
  - Full weight matrices contain ~`311M` non-embedding connections (`SmolLM2`) and ~`2.77B` weight edges (`Qwen2.5-3B`) — rendering all weight edges simultaneously would require ~`12.4 GB` to `110 GB` of vertex memory alone, exceeding both desktop browser limits and the `6 GB` laptop RTX 4050 VRAM.
  - Visualizer B therefore renders **all logical neurons simultaneously** (`FULL_NEURONS_BOUNDED_EDGES`) while capping dense `gl.LINES` edges by `recommendedMaxEdgeCount` (`360,000` on discrete/high-tier GPUs, `180,000` default) and reporting exact `Connections Deferred`.

## 2. Safeguards

1. **Progressive Chunked Buffer Upload:** Uploads `140,000` neurons per `requestAnimationFrame` via `gl.bufferSubData` so the UI thread remains interactive.
2. **Cooperative Cancellation:** Clicking `Cancel Render` halts remaining chunk uploads and marks status `CANCELLED`.
3. **Partial Safety Budget Slider:** Reducing `Neuron Budget Cap` below `total_logical_neurons` triggers explicit `PARTIAL_OVERFLOW` status and exact `Neurons Deferred` accounting.
4. **WebGL Context Recovery:** Intercepts `webglcontextlost` (`preventDefault()`) and restores cleanly on `webglcontextrestored`.
