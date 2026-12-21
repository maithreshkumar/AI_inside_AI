# Neural Visualizer A vs Neural Visualizer B — Objective Comparison

Comparison grounded in observed runs of [`neural-visualizer-scalable/`](file:///E:/AI%20inside%20AI/neural-visualizer-scalable/) (Visualizer A on `:5174`), [`neural-visualizer-full/`](file:///E:/AI%20inside%20AI/neural-visualizer-full/) (Visualizer B on `:5175`), and [`visualizer_comparison.json`](file:///E:/AI%20inside%20AI/experiments/results/ui_redesign/visualizer_comparison.json).

## 1. Measured Browser Metrics (Chrome on Windows 11)

Browser GPU detected by Chrome WebGL2 probe: `ANGLE (Intel, Intel(R) UHD Graphics (0x00004688) Direct3D11 vs_5_0 ps_5_0, D3D11)`, `WebGPU Available: true` (while PyTorch CUDA model inference ran concurrently on `NVIDIA GeForce RTX 4050 Laptop GPU`).

| Metric | Visualizer A (`:5174` Scalable HiDPI 2D) | Visualizer B (`:5175` Full-Detail WebGL2) |
|---|---|---|
| Rendering approach | Hierarchical progressive Canvas2D drill-down | Single-scene `gl.drawArraysInstanced` SDF discs + batched `gl.LINES` |
| Initial architecture load (`arch_v1`) | `49.9 ms` (`2.6 ms` Canvas paint) |Progressive GPU buffer upload: `476 ms` (SmolLM2), `749 ms` (Qwen2.5-3B) |
| Neurons rendered simultaneously (SmolLM2) | `~312` summary nodes (overview) / `33` nodes + `35` edges (L0) | `388,992` / `388,992` (`100%` of logical neurons, `0` deferred) |
| Neurons rendered simultaneously (Qwen2.5-3B) | Bounded per-block & paginated `<= 256`/page | `1,335,680` / `1,335,680` (`100%` of logical neurons, `0` deferred) |
| Dense connections rendered | Bounded per selected neuron (`<= 256` fan-in edges) | `45,000` `gl.LINES` (`408,962,040` deferred on SmolLM2; `3,396,966,456` deferred on Qwen2.5-3B) |
| Measured interactive FPS | **`84 FPS`** (Layer 0 screenshot inspection) | **`5–8 FPS`** (`5 FPS` on SmolLM2, `8 FPS` on Qwen2.5-3B) |
| Measured JS Heap | **`18.0–18.2 MiB`** | **`14.4–25.1 MB`** (`+ 10.62–32.29 MiB` WebGL vertex buffers) |
| Single-neuron & weight inspection clarity | Crisp labeled components (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) & fan-in table | Dense macro panorama; requires zooming deeply into clusters to pick |

## 2. Visual Evidence

- Visualizer A Layer 0 (`84 FPS`): [`visualizer_a_layer0.png`](file:///E:/AI%20inside%20AI/experiments/results/ui_redesign/screenshots/visualizer_a_layer0.png)
- Visualizer B Qwen2.5-3B 1.335M neurons (`8 FPS`): [`visualizer_b_qwen3b.png`](file:///E:/AI%20inside%20AI/experiments/results/ui_redesign/screenshots/visualizer_b_qwen3b.png)

## 3. Recommendation

- **Use Visualizer A (`:5174`) for daily engineering inspection, layer debugging, and weight verification:** `84 FPS`, instant sub-`5 ms` frame paint, clear GQA/SwiGLU component topology, zero visual clutter, and exact paginated scalar inspection.
- **Use Visualizer B (`:5175`) as a macro capacity demonstration & density experiment:** proves full-neuron (`1.335M` instances) WebGL2 GPU instancing is feasible in `32.29 MiB` VRAM within `749 ms`, while demonstrating mathematically and visually why full dense weight edges (`~3.397B` for Qwen2.5-3B) must always be budgeted rather than drawn naively.
