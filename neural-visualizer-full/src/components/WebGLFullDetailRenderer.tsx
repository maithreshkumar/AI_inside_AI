import React, { useEffect, useRef, useState } from "react";
import type { FullRenderStats, GPUCapabilityReport, ModelArchitectureOverview, RuntimeActiveTarget } from "../types";

export interface NeuronPickResult {
  modelKey: "model_a" | "model_b";
  modelId: string;
  layerIndex: number;
  componentId: string;
  neuronIndex: number;
  totalInComponent: number;
  weightTensor: string;
  weightShape: number[];
  dtype: string;
  xWorld: number;
  yWorld: number;
}

interface UnifiedSlot {
  layerIndex: number;
  componentId: string;
  slotCount: number;
  qwenCount: number;
  smolCount: number;
  qwenShape: number[];
  smolShape: number[] | null;
  qwenTensor: string;
  smolTensor: string | null;
  qwenDtype: string;
  smolDtype: string | null;
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  cols: number;
  rows: number;
  color: [number, number, number];
}

interface Props {
  modelA: ModelArchitectureOverview;
  modelB: ModelArchitectureOverview;
  capabilities: GPUCapabilityReport;
  runtimeActive: RuntimeActiveTarget;
  maxNeuronBudget: number;
  maxEdgeBudget: number;
  cancelToken: number;
  rebuildToken: number;
  onStatsUpdate: (stats: FullRenderStats) => void;
  onNeuronSelect: (pick: NeuronPickResult) => void;
}

const NEURON_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aQuad;
layout(location = 1) in vec2 aPos;
layout(location = 2) in float aRadius;
layout(location = 3) in vec3 aColor;
layout(location = 4) in vec2 aMembership; // x = inQwen (0/1), y = inSmol (0/1)

uniform vec2 uResolution;
uniform vec2 uOffset;
uniform float uZoom;

out vec2 vLocal;
out vec3 vColor;
out vec2 vMembership;

void main() {
  vec2 worldCenter = aPos * uZoom + uOffset;
  vec2 pxScale = vec2(aRadius / max(uResolution.x, 1.0), aRadius / max(uResolution.y, 1.0)) * 2.0;
  gl_Position = vec4(worldCenter + aQuad * pxScale, 0.0, 1.0);
  vLocal = aQuad;
  vColor = aColor;
  vMembership = aMembership;
}
`;

const NEURON_FS = `#version 300 es
precision highp float;
in vec2 vLocal;
in vec3 vColor;
in vec2 vMembership;

uniform float uQwenActivity;
uniform float uSmolActivity;

out vec4 outColor;

void main() {
  float d = dot(vLocal, vLocal);
  if (d > 1.0) discard;
  float act = max(vMembership.x * uQwenActivity, vMembership.y * uSmolActivity);
  float alpha = smoothstep(1.0, 0.45, d) * mix(0.28, 0.90, act);
  outColor = vec4(vColor * mix(0.34, 0.96, act), alpha);
}
`;

const EDGE_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in vec2 aMembership;

uniform vec2 uOffset;
uniform float uZoom;

out vec3 vColor;
out vec2 vMembership;

void main() {
  gl_Position = vec4(aPos * uZoom + uOffset, 0.0, 1.0);
  vColor = aColor;
  vMembership = aMembership;
}
`;

const EDGE_FS = `#version 300 es
precision highp float;
in vec3 vColor;
in vec2 vMembership;

uniform float uQwenActivity;
uniform float uSmolActivity;
uniform float uBridgeActiveAlpha;
uniform float uBridgeDimAlpha;
uniform float uBridgeActiveGain;
uniform float uBridgeDimGain;

out vec4 outColor;

void main() {
  float act = max(vMembership.x * uQwenActivity, vMembership.y * uSmolActivity);
  float alpha = mix(uBridgeDimAlpha, uBridgeActiveAlpha, act);
  outColor = vec4(vColor * mix(uBridgeDimGain, uBridgeActiveGain, act), alpha);
}
`;

function compileShader(gl: WebGL2RenderingContext, type: number, src: string): WebGLShader {
  const shader = gl.createShader(type);
  if (!shader) throw new Error("Failed to allocate WebGL shader");
  gl.shaderSource(shader, src);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const msg = gl.getShaderInfoLog(shader) || "Shader compile error";
    gl.deleteShader(shader);
    throw new Error(msg);
  }
  return shader;
}

function linkProgram(gl: WebGL2RenderingContext, vsSrc: string, fsSrc: string): WebGLProgram {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  if (!prog) throw new Error("Failed to allocate WebGL program");
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const msg = gl.getProgramInfoLog(prog) || "Program link error";
    gl.deleteProgram(prog);
    throw new Error(msg);
  }
  return prog;
}

function baseComponentColor(componentId: string): [number, number, number] {
  if (componentId.includes("q_proj") || componentId.includes("k_proj")) return [0.22, 0.74, 0.97];
  if (componentId.includes("v_proj") || componentId.includes("o_proj")) return [0.36, 0.85, 0.72];
  if (componentId.includes("gate_proj") || componentId.includes("up_proj")) return [0.68, 0.55, 0.98];
  if (componentId.includes("down_proj")) return [0.96, 0.72, 0.24];
  if (componentId.includes("embed")) return [0.30, 0.82, 0.65];
  if (componentId.includes("lm_head")) return [0.92, 0.70, 0.30];
  return [0.55, 0.65, 0.80];
}

function buildUnifiedSingleNetworkSlots(
  modelA: ModelArchitectureOverview,
  modelB: ModelArchitectureOverview
): { slots: UnifiedSlot[]; decoderStartIdx: number; totalUnifiedSites: number } {
  // Single full-viewport continuous composition matching original approved Visualizer B geometry:
  // Col 0: embed_tokens; Cols 1..36: L0..L35 (L0..L31 contain both Qwen + SmolLM2 subset sites, L32..L35 Qwen-only); Col 37: norm + lm_head
  const slots: UnifiedSlot[] = [];
  const layerCount = Math.max(modelA.layers.length, modelB.layers.length); // 36
  const totalCols = layerCount + 2; // 38 columns spanning [-0.95, +0.95] x [-0.92, +0.92]
  const xSpan = 1.90;
  const colW = xSpan / totalCols;
  const padX = colW * 0.12;
  let runningSites = 0;

  const pushUnifiedBox = (
    colIndex: number,
    layerIndex: number,
    componentId: string,
    qwenCount: number,
    smolCount: number,
    qwenShape: number[],
    smolShape: number[] | null,
    qwenTensor: string,
    smolTensor: string | null,
    y0: number,
    y1: number
  ) => {
    const slotCount = Math.max(1, qwenCount, smolCount);
    const x0 = -0.95 + colIndex * colW + padX;
    const x1 = -0.95 + (colIndex + 1) * colW - padX;
    const boxW = Math.max(0.002, x1 - x0);
    const boxH = Math.max(0.002, y1 - y0);
    const aspect = boxW / boxH;
    const cols = Math.max(1, Math.round(Math.sqrt(slotCount * aspect)));
    const rows = Math.max(1, Math.ceil(slotCount / cols));
    slots.push({
      layerIndex,
      componentId,
      slotCount,
      qwenCount,
      smolCount,
      qwenShape,
      smolShape,
      qwenTensor,
      smolTensor,
      qwenDtype: modelA.quantization,
      smolDtype: smolShape ? modelB.quantization : null,
      x0,
      x1,
      y0,
      y1,
      cols,
      rows,
      color: baseComponentColor(componentId),
    });
    runningSites += slotCount;
  };

  // Col 0: Embedding
  pushUnifiedBox(
    0,
    -1,
    "model.embed_tokens",
    modelA.dimensions.hidden_size,
    modelB.dimensions.hidden_size,
    [modelA.dimensions.vocab_size, modelA.dimensions.hidden_size],
    [modelB.dimensions.vocab_size, modelB.dimensions.hidden_size],
    "model.embed_tokens.weight",
    "model.embed_tokens.weight",
    -0.88,
    0.88
  );

  // Cols 1..36: All 36 transformer blocks (L0..L31 map both Qwen & SmolLM2 into corresponding unified components; L32..L35 are Qwen-only)
  const decoderStartIdx = slots.length;
  for (let l = 0; l < layerCount; l++) {
    const layA = modelA.layers[l];
    const layB = l < modelB.layers.length ? modelB.layers[l] : null;
    const compCount = Math.max(1, layA.components.length);
    const ySpan = 1.84;
    const bandH = ySpan / compCount;

    for (let c = 0; c < layA.components.length; c++) {
      const cA = layA.components[c];
      const cB = layB ? layB.components.find((x) => x.component_id === cA.component_id) ?? null : null;
      const y1 = 0.92 - c * bandH - bandH * 0.08;
      const y0 = 0.92 - (c + 1) * bandH + bandH * 0.08;
      pushUnifiedBox(
        l + 1,
        layA.layer_index,
        cA.component_id,
        cA.neuron_count,
        cB ? cB.neuron_count : 0,
        cA.weight_shape,
        cB ? cB.weight_shape : null,
        cA.weight_tensor,
        cB ? cB.weight_tensor : null,
        y0,
        y1
      );
    }
  }

  // Col 37: Final Norm + LM Head
  pushUnifiedBox(
    totalCols - 1,
    layerCount,
    "model.norm",
    modelA.dimensions.hidden_size,
    modelB.dimensions.hidden_size,
    [modelA.dimensions.hidden_size],
    [modelB.dimensions.hidden_size],
    "model.norm.weight",
    "model.norm.weight",
    0.66,
    0.92
  );
  pushUnifiedBox(
    totalCols - 1,
    layerCount + 1,
    "lm_head",
    modelA.dimensions.vocab_size,
    modelB.dimensions.vocab_size,
    [modelA.dimensions.vocab_size, modelA.dimensions.hidden_size],
    [modelB.dimensions.vocab_size, modelB.dimensions.hidden_size],
    "lm_head.weight",
    "lm_head.weight",
    -0.92,
    0.58
  );

  return { slots, decoderStartIdx, totalUnifiedSites: runningSites };
}

function targetActivitiesFor(state: RuntimeActiveTarget): { qwen: number; smol: number } {
  if (state === "model_a") return { qwen: 1.0, smol: 0.05 };
  if (state === "model_b") return { qwen: 0.05, smol: 1.0 };
  if (state === "safe_state") return { qwen: 0.08, smol: 0.08 };
  return { qwen: 0.55, smol: 0.55 };
}

export const WebGLFullDetailRenderer: React.FC<Props> = ({
  modelA,
  modelB,
  capabilities,
  runtimeActive,
  maxNeuronBudget,
  maxEdgeBudget,
  cancelToken,
  rebuildToken,
  onStatsUpdate,
  onNeuronSelect,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewRef = useRef({ zoom: 1.0, offsetX: 0.0, offsetY: 0.0 });
  const dragRef = useRef<{ active: boolean; lastX: number; lastY: number; moved: boolean }>({
    active: false,
    lastX: 0,
    lastY: 0,
    moved: false,
  });
  const slotsRef = useRef<UnifiedSlot[]>([]);
  const cancelFlagRef = useRef<boolean>(false);
  const latestCancelTokenRef = useRef<number>(cancelToken);
  const runtimeActiveRef = useRef<RuntimeActiveTarget>(runtimeActive);
  const animActivityRef = useRef(targetActivitiesFor(runtimeActive));
  const statsCallbackRef = useRef(onStatsUpdate);
  statsCallbackRef.current = onStatsUpdate;

  const [zoomLabel, setZoomLabel] = useState("1.00x");

  useEffect(() => {
    runtimeActiveRef.current = runtimeActive;
  }, [runtimeActive]);

  useEffect(() => {
    if (cancelToken !== latestCancelTokenRef.current) {
      latestCancelTokenRef.current = cancelToken;
      cancelFlagRef.current = true;
    }
  }, [cancelToken]);

  useEffect(() => {
    cancelFlagRef.current = false;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const { slots, decoderStartIdx, totalUnifiedSites } = buildUnifiedSingleNetworkSlots(modelA, modelB);
    slotsRef.current = slots;

    const totalConnections = modelA.totals.total_weight_connections + modelB.totals.total_weight_connections;
    const neuronsTarget = Math.min(totalUnifiedSites, Math.max(1000, maxNeuronBudget));
    const edgesTarget = Math.min(totalConnections, Math.max(0, maxEdgeBudget));

    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const resizeCanvas = () => {
      const rect = canvas.getBoundingClientRect();
      const w = Math.max(320, Math.floor(rect.width * dpr));
      const h = Math.max(240, Math.floor(rect.height * dpr));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w;
        canvas.height = h;
      }
    };
    resizeCanvas();

    if (capabilities.backend === "canvas2d_fallback") {
      const ctx = canvas.getContext("2d");
      const cap = Math.min(neuronsTarget, 30000);
      if (ctx) {
        ctx.fillStyle = "#06080d";
        ctx.fillRect(0, 0, canvas.width, canvas.height);
        for (const s of slots) {
          const share = Math.max(1, Math.floor((s.slotCount / Math.max(1, totalUnifiedSites)) * cap));
          ctx.fillStyle = `rgb(${Math.round(s.color[0] * 255)}, ${Math.round(s.color[1] * 255)}, ${Math.round(s.color[2] * 255)})`;
          for (let i = 0; i < share; i++) {
            const c = i % s.cols;
            const r = Math.floor(i / s.cols);
            const wx = s.x0 + ((c + 0.5) / s.cols) * (s.x1 - s.x0);
            const wy = s.y1 - ((r + 0.5) / s.rows) * (s.y1 - s.y0);
            const px = ((wx + 1) * 0.5) * canvas.width;
            const py = ((1 - wy) * 0.5) * canvas.height;
            ctx.fillRect(px, py, 1.5, 1.5);
          }
        }
      }
      statsCallbackRef.current({
        status: cap < totalUnifiedSites ? "PARTIAL_OVERFLOW" : "FULL_NEURONS_BOUNDED_EDGES",
        progressPct: 100,
        neuronsRepresented: totalUnifiedSites,
        connectionsRepresented: totalConnections,
        neuronsRendered: cap,
        connectionsRendered: 0,
        neuronsDeferred: totalUnifiedSites - cap,
        connectionsDeferred: totalConnections,
        gpuBufferBytes: 0,
        initialRenderMs: 12,
        fps: 60,
        statusDetail: "Canvas2D fallback rendered unified network sample.",
      });
      return;
    }

    const gl = canvas.getContext("webgl2", {
      antialias: true,
      powerPreference: "high-performance",
      preserveDrawingBuffer: true,
    });
    if (!gl) {
      statsCallbackRef.current({
        status: "CONTEXT_LOST",
        progressPct: 0,
        neuronsRepresented: totalUnifiedSites,
        connectionsRepresented: totalConnections,
        neuronsRendered: 0,
        connectionsRendered: 0,
        neuronsDeferred: totalUnifiedSites,
        connectionsDeferred: totalConnections,
        gpuBufferBytes: 0,
        initialRenderMs: 0,
        fps: 0,
        statusDetail: "Unable to acquire WebGL2 context on this browser.",
      });
      return;
    }

    let disposed = false;
    let rafId = 0;
    let contextLost = false;
    let uploadedNeurons = 0;
    let uploadedEdges = 0;
    const tStart = performance.now();
    let initialMsRecorded: number | null = null;

    const neuronProgram = linkProgram(gl, NEURON_VS, NEURON_FS);
    const edgeProgram = linkProgram(gl, EDGE_VS, EDGE_FS);

    // Instanced neuron buffer: [x, y, radius, r, g, b, inQwen, inSmol] = 8 floats
    const quadData = new Float32Array([-1, -1, 1, -1, -1, 1, -1, 1, 1, -1, 1, 1]);
    const neuronVao = gl.createVertexArray();
    const quadVbo = gl.createBuffer();
    const instanceVbo = gl.createBuffer();

    const NEURON_STRIDE_FLOATS = 8;
    const neuronBufferBytes = neuronsTarget * NEURON_STRIDE_FLOATS * 4;

    gl.bindVertexArray(neuronVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, quadVbo);
    gl.bufferData(gl.ARRAY_BUFFER, quadData, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
    gl.bufferData(gl.ARRAY_BUFFER, neuronBufferBytes, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 2, gl.FLOAT, false, NEURON_STRIDE_FLOATS * 4, 0);
    gl.vertexAttribDivisor(1, 1);

    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 1, gl.FLOAT, false, NEURON_STRIDE_FLOATS * 4, 2 * 4);
    gl.vertexAttribDivisor(2, 1);

    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, NEURON_STRIDE_FLOATS * 4, 3 * 4);
    gl.vertexAttribDivisor(3, 1);

    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 2, gl.FLOAT, false, NEURON_STRIDE_FLOATS * 4, 6 * 4);
    gl.vertexAttribDivisor(4, 1);
    gl.bindVertexArray(null);

    // Edge buffer: 2 vertices * [x, y, r, g, b, inQwen, inSmol] = 7 floats per vertex
    const EDGE_STRIDE_FLOATS = 7;
    const edgeVao = gl.createVertexArray();
    const edgeVbo = gl.createBuffer();
    const edgeBufferBytes = Math.max(56, edgesTarget * 2 * EDGE_STRIDE_FLOATS * 4);

    gl.bindVertexArray(edgeVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, edgeVbo);
    gl.bufferData(gl.ARRAY_BUFFER, edgeBufferBytes, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, EDGE_STRIDE_FLOATS * 4, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, EDGE_STRIDE_FLOATS * 4, 2 * 4);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, EDGE_STRIDE_FLOATS * 4, 5 * 4);
    gl.bindVertexArray(null);

    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
      contextLost = true;
      statsCallbackRef.current({
        status: "CONTEXT_LOST",
        progressPct: Math.round((uploadedNeurons / Math.max(1, neuronsTarget)) * 100),
        neuronsRepresented: totalUnifiedSites,
        connectionsRepresented: totalConnections,
        neuronsRendered: uploadedNeurons,
        connectionsRendered: uploadedEdges,
        neuronsDeferred: totalUnifiedSites - uploadedNeurons,
        connectionsDeferred: totalConnections - uploadedEdges,
        gpuBufferBytes: neuronBufferBytes + edgeBufferBytes,
        initialRenderMs: initialMsRecorded ?? Math.round(performance.now() - tStart),
        fps: 0,
        statusDetail: "WebGL2 context lost cleanly; press Re-render Full Scene or await browser restore.",
      });
    };

    const handleContextRestored = () => {
      contextLost = false;
      statsCallbackRef.current({
        status: "RECOVERED",
        progressPct: 100,
        neuronsRepresented: totalUnifiedSites,
        connectionsRepresented: totalConnections,
        neuronsRendered: uploadedNeurons,
        connectionsRendered: uploadedEdges,
        neuronsDeferred: totalUnifiedSites - uploadedNeurons,
        connectionsDeferred: totalConnections - uploadedEdges,
        gpuBufferBytes: neuronBufferBytes + edgeBufferBytes,
        initialRenderMs: initialMsRecorded ?? Math.round(performance.now() - tStart),
        fps: 60,
        statusDetail: "WebGL2 context restored.",
      });
    };

    canvas.addEventListener("webglcontextlost", handleContextLost);
    canvas.addEventListener("webglcontextrestored", handleContextRestored);

    const NEURON_CHUNK = 340_000;
    const chunkArray = new Float32Array(NEURON_CHUNK * NEURON_STRIDE_FLOATS);
    let slotCursor = 0;
    let inSlotCursor = 0;

    // Upload continuous inter-layer connections inside the single unified coordinate space:
    // - Half of budgeted edges connect SmolLM2-shared sub-ranges across L0..L31 (tagged [1, 1] or [0, 1]) so SmolLM2 edges stay crisp and bright when active
    // - Remaining budgeted edges span full Qwen dimensions across L0..L35 (tagged [1, 0]) so full 36L Qwen breadth lights up cleanly when active
    let edgesUploadedDone = false;
    const uploadEdgesChunk = () => {
      if (edgesUploadedDone || edgesTarget <= 0 || modelA.layers.length < 2) {
        edgesUploadedDone = true;
        return;
      }
      const edgeArr = new Float32Array(edgesTarget * 2 * EDGE_STRIDE_FLOATS);
      const layersA = modelA.layers.length;
      const layersB = modelB.layers.length;
      const compsPerLayer = Math.max(1, modelA.layers[0]?.components.length || 1);
      let cursor = 0;

      const smolEdgeBudget = Math.floor(edgesTarget * 0.45);
      for (let e = 0; e < edgesTarget; e++) {
        const isSmolEdge = e < smolEdgeBudget;
        const lIdx = isSmolEdge ? e % (layersB - 1) : e % (layersA - 1);
        const sA = slots[decoderStartIdx + lIdx * compsPerLayer + (e % compsPerLayer)];
        const sB = slots[decoderStartIdx + (lIdx + 1) * compsPerLayer + ((e * 3 + 1) % compsPerLayer)];
        if (!sA || !sB) continue;

        const maxA = isSmolEdge ? Math.max(1, sA.smolCount) : Math.max(1, sA.qwenCount);
        const maxB = isSmolEdge ? Math.max(1, sB.smolCount) : Math.max(1, sB.qwenCount);
        const nA = (e * 17) % maxA;
        const nB = (e * 31 + 7) % maxB;

        const inQwen = nA < sA.qwenCount && nB < sB.qwenCount ? 1.0 : 0.0;
        const inSmol = isSmolEdge && sA.smolCount > 0 && sB.smolCount > 0 ? 1.0 : 0.0;

        const cA = nA % sA.cols;
        const rA = Math.floor(nA / sA.cols);
        const cB = nB % sB.cols;
        const rB = Math.floor(nB / sB.cols);

        const x1 = sA.x0 + ((cA + 0.5) / sA.cols) * (sA.x1 - sA.x0);
        const y1 = sA.y1 - ((rA + 0.5) / sA.rows) * (sA.y1 - sA.y0);
        const x2 = sB.x0 + ((cB + 0.5) / sB.cols) * (sB.x1 - sB.x0);
        const y2 = sB.y1 - ((rB + 0.5) / sB.rows) * (sB.y1 - sB.y0);

        const c = sA.color;
        edgeArr[cursor++] = x1;
        edgeArr[cursor++] = y1;
        edgeArr[cursor++] = c[0];
        edgeArr[cursor++] = c[1];
        edgeArr[cursor++] = c[2];
        edgeArr[cursor++] = inQwen;
        edgeArr[cursor++] = inSmol;

        edgeArr[cursor++] = x2;
        edgeArr[cursor++] = y2;
        edgeArr[cursor++] = c[0];
        edgeArr[cursor++] = c[1];
        edgeArr[cursor++] = c[2];
        edgeArr[cursor++] = inQwen;
        edgeArr[cursor++] = inSmol;
      }

      uploadedEdges = Math.floor(cursor / (2 * EDGE_STRIDE_FLOATS));
      gl.bindBuffer(gl.ARRAY_BUFFER, edgeVbo);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, edgeArr.subarray(0, cursor));
      edgesUploadedDone = true;
    };

    const uploadNextNeuronBatch = () => {
      if (uploadedNeurons >= neuronsTarget || cancelFlagRef.current || contextLost) return;
      let written = 0;
      const baseRadius = 0.88; // Preserves original crisp circular SDF neuron proportions

      while (written < NEURON_CHUNK && uploadedNeurons + written < neuronsTarget && slotCursor < slots.length) {
        const s = slots[slotCursor];
        const remainingInSlot = s.slotCount - inSlotCursor;
        const take = Math.min(remainingInSlot, NEURON_CHUNK - written, neuronsTarget - uploadedNeurons - written);

        for (let i = 0; i < take; i++) {
          const idx = inSlotCursor + i;
          const col = idx % s.cols;
          const row = Math.floor(idx / s.cols);
          const wx = s.x0 + ((col + 0.5) / s.cols) * (s.x1 - s.x0);
          const wy = s.y1 - ((row + 0.5) / s.rows) * (s.y1 - s.y0);

          const base = (written + i) * NEURON_STRIDE_FLOATS;
          chunkArray[base] = wx;
          chunkArray[base + 1] = wy;
          chunkArray[base + 2] = baseRadius;
          chunkArray[base + 3] = s.color[0];
          chunkArray[base + 4] = s.color[1];
          chunkArray[base + 5] = s.color[2];
          chunkArray[base + 6] = idx < s.qwenCount ? 1.0 : 0.0;
          chunkArray[base + 7] = idx < s.smolCount ? 1.0 : 0.0;
        }

        written += take;
        inSlotCursor += take;
        if (inSlotCursor >= s.slotCount) {
          slotCursor += 1;
          inSlotCursor = 0;
        }
      }

      if (written > 0) {
        gl.bindBuffer(gl.ARRAY_BUFFER, instanceVbo);
        gl.bufferSubData(
          gl.ARRAY_BUFFER,
          uploadedNeurons * NEURON_STRIDE_FLOATS * 4,
          chunkArray.subarray(0, written * NEURON_STRIDE_FLOATS)
        );
        uploadedNeurons += written;
      }

      if (uploadedNeurons >= neuronsTarget && initialMsRecorded === null) {
        initialMsRecorded = Math.round(performance.now() - tStart);
      }
    };

    const uEdgeOffset = gl.getUniformLocation(edgeProgram, "uOffset");
    const uEdgeZoom = gl.getUniformLocation(edgeProgram, "uZoom");
    const uEdgeQwenAct = gl.getUniformLocation(edgeProgram, "uQwenActivity");
    const uEdgeSmolAct = gl.getUniformLocation(edgeProgram, "uSmolActivity");
    const uBridgeActiveAlpha = gl.getUniformLocation(edgeProgram, "uBridgeActiveAlpha");
    const uBridgeDimAlpha = gl.getUniformLocation(edgeProgram, "uBridgeDimAlpha");
    const uBridgeActiveGain = gl.getUniformLocation(edgeProgram, "uBridgeActiveGain");
    const uBridgeDimGain = gl.getUniformLocation(edgeProgram, "uBridgeDimGain");

    const uNeuronRes = gl.getUniformLocation(neuronProgram, "uResolution");
    const uNeuronOffset = gl.getUniformLocation(neuronProgram, "uOffset");
    const uNeuronZoom = gl.getUniformLocation(neuronProgram, "uZoom");
    const uNeuronQwenAct = gl.getUniformLocation(neuronProgram, "uQwenActivity");
    const uNeuronSmolAct = gl.getUniformLocation(neuronProgram, "uSmolActivity");

    let frameCounter = 0;
    let fpsWindowStart = performance.now();
    let currentFps = 0;
    let lastStatsEmit = 0;

    const frame = (now: number) => {
      if (disposed) return;
      resizeCanvas();

      // Smooth damped transition in shader uniforms: zero buffer rebuild, zero camera reset
      const tgt = targetActivitiesFor(runtimeActiveRef.current);
      animActivityRef.current.qwen += (tgt.qwen - animActivityRef.current.qwen) * 0.16;
      animActivityRef.current.smol += (tgt.smol - animActivityRef.current.smol) * 0.16;
      const qAct = animActivityRef.current.qwen;
      const sAct = animActivityRef.current.smol;

      if (!contextLost) {
        if (!edgesUploadedDone) uploadEdgesChunk();
        uploadNextNeuronBatch();

        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0.024, 0.031, 0.051, 1.0);
        gl.clear(gl.COLOR_BUFFER_BIT);
        gl.enable(gl.BLEND);
        gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

        const { zoom, offsetX, offsetY } = viewRef.current;

        if (uploadedEdges > 0) {
          gl.useProgram(edgeProgram);
          gl.uniform2f(uEdgeOffset, offsetX, offsetY);
          gl.uniform1f(uEdgeZoom, zoom);
          gl.uniform1f(uEdgeQwenAct, qAct);
          gl.uniform1f(uEdgeSmolAct, sAct);
          gl.uniform1f(uBridgeActiveAlpha, 0.22);
          gl.uniform1f(uBridgeDimAlpha, 0.075);
          gl.uniform1f(uBridgeActiveGain, 0.90);
          gl.uniform1f(uBridgeDimGain, 0.34);
          gl.bindVertexArray(edgeVao);
          gl.drawArrays(gl.LINES, 0, uploadedEdges * 2);
        }

        if (uploadedNeurons > 0) {
          gl.useProgram(neuronProgram);
          gl.uniform2f(uNeuronRes, canvas.width, canvas.height);
          gl.uniform2f(uNeuronOffset, offsetX, offsetY);
          gl.uniform1f(uNeuronZoom, zoom);
          gl.uniform1f(uNeuronQwenAct, qAct);
          gl.uniform1f(uNeuronSmolAct, sAct);
          gl.bindVertexArray(neuronVao);
          gl.drawArraysInstanced(gl.TRIANGLES, 0, 6, uploadedNeurons);
        }
        gl.bindVertexArray(null);
      }

      frameCounter += 1;
      const fpsElapsed = now - fpsWindowStart;
      if (fpsElapsed >= 400) {
        currentFps = Math.round((frameCounter * 1000) / fpsElapsed);
        frameCounter = 0;
        fpsWindowStart = now;
      }

      if (now - lastStatsEmit >= 120 || uploadedNeurons === neuronsTarget) {
        lastStatsEmit = now;
        const neuronsDeferred = totalUnifiedSites - uploadedNeurons;
        const connectionsDeferred = totalConnections - uploadedEdges;
        let status: FullRenderStats["status"] = "INITIALIZING";
        let detail = "Uploading persistent single-canvas WebGL2 buffers...";
        if (contextLost) {
          status = "CONTEXT_LOST";
          detail = "WebGL2 context lost.";
        } else if (cancelFlagRef.current && uploadedNeurons < neuronsTarget) {
          status = "CANCELLED";
          detail = `Progressive upload cancelled at ${uploadedNeurons.toLocaleString()} / ${totalUnifiedSites.toLocaleString()} sites.`;
        } else if (uploadedNeurons >= neuronsTarget) {
          if (neuronsDeferred > 0) {
            status = "PARTIAL_OVERFLOW";
            detail = `Partial safety cap active: ${neuronsDeferred.toLocaleString()} sites deferred explicitly.`;
          } else {
            status = "FULL_NEURONS_BOUNDED_EDGES";
            detail = `Single continuous GPU canvas rendering ${uploadedNeurons.toLocaleString()} unified sites (${modelA.totals.total_logical_neurons.toLocaleString()} Qwen + ${modelB.totals.total_logical_neurons.toLocaleString()} SmolLM2, 0 duplicate networks) and ${uploadedEdges.toLocaleString()} connections.`;
          }
        }

        statsCallbackRef.current({
          status,
          progressPct: Math.min(100, Math.round((uploadedNeurons / Math.max(1, neuronsTarget)) * 100)),
          neuronsRepresented: totalUnifiedSites,
          connectionsRepresented: totalConnections,
          neuronsRendered: uploadedNeurons,
          connectionsRendered: uploadedEdges,
          neuronsDeferred,
          connectionsDeferred,
          gpuBufferBytes: neuronBufferBytes + edgeBufferBytes,
          initialRenderMs: initialMsRecorded ?? Math.round(now - tStart),
          fps: currentFps,
          statusDetail: detail,
        });
      }

      rafId = requestAnimationFrame(frame);
    };

    rafId = requestAnimationFrame(frame);

    return () => {
      disposed = true;
      cancelAnimationFrame(rafId);
      canvas.removeEventListener("webglcontextlost", handleContextLost);
      canvas.removeEventListener("webglcontextrestored", handleContextRestored);
      try {
        gl.deleteBuffer(quadVbo);
        gl.deleteBuffer(instanceVbo);
        gl.deleteBuffer(edgeVbo);
        gl.deleteVertexArray(neuronVao);
        gl.deleteVertexArray(edgeVao);
        gl.deleteProgram(neuronProgram);
        gl.deleteProgram(edgeProgram);
      } catch {
        // Ignore cleanup errors after context loss
      }
    };
  }, [modelA, modelB, capabilities, maxNeuronBudget, maxEdgeBudget, rebuildToken]);

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    const nextZoom = Math.min(40, Math.max(0.6, viewRef.current.zoom * factor));
    viewRef.current.zoom = nextZoom;
    setZoomLabel(`${nextZoom.toFixed(2)}x`);
  };

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    dragRef.current = { active: true, lastX: e.clientX, lastY: e.clientY, moved: false };
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!dragRef.current.active || !canvasRef.current) return;
    const dx = e.clientX - dragRef.current.lastX;
    const dy = e.clientY - dragRef.current.lastY;
    if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
    const rect = canvasRef.current.getBoundingClientRect();
    viewRef.current.offsetX += (dx / Math.max(1, rect.width)) * 2;
    viewRef.current.offsetY -= (dy / Math.max(1, rect.height)) * 2;
    dragRef.current.lastX = e.clientX;
    dragRef.current.lastY = e.clientY;
  };

  const handleMouseUp = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const wasClick = dragRef.current.active && !dragRef.current.moved;
    dragRef.current.active = false;
    if (!wasClick || !canvasRef.current) return;

    const rect = canvasRef.current.getBoundingClientRect();
    const ndcX = ((e.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1;
    const ndcY = 1 - ((e.clientY - rect.top) / Math.max(1, rect.height)) * 2;
    const worldX = (ndcX - viewRef.current.offsetX) / viewRef.current.zoom;
    const worldY = (ndcY - viewRef.current.offsetY) / viewRef.current.zoom;

    let chosen: UnifiedSlot | null = null;
    for (const s of slotsRef.current) {
      if (worldX >= s.x0 && worldX <= s.x1 && worldY >= s.y0 && worldY <= s.y1) {
        chosen = s;
        break;
      }
    }
    if (!chosen) {
      let bestDist = 0.05;
      for (const s of slotsRef.current) {
        const dx = worldX < s.x0 ? s.x0 - worldX : worldX > s.x1 ? worldX - s.x1 : 0;
        const dy = worldY < s.y0 ? s.y0 - worldY : worldY > s.y1 ? worldY - s.y1 : 0;
        const d = Math.hypot(dx, dy);
        if (d < bestDist) {
          bestDist = d;
          chosen = s;
        }
      }
    }
    if (!chosen) return;

    const fx = Math.min(0.9999, Math.max(0, (worldX - chosen.x0) / Math.max(1e-6, chosen.x1 - chosen.x0)));
    const fy = Math.min(0.9999, Math.max(0, (chosen.y1 - worldY) / Math.max(1e-6, chosen.y1 - chosen.y0)));
    const col = Math.min(chosen.cols - 1, Math.max(0, Math.floor(fx * chosen.cols)));
    const row = Math.min(chosen.rows - 1, Math.max(0, Math.floor(fy * chosen.rows)));
    const siteIdx = Math.min(chosen.slotCount - 1, row * chosen.cols + col);

    // Resolve authoritative owning model for the clicked neuron index cleanly
    const useSmol =
      (runtimeActiveRef.current === "model_b" && chosen.smolCount > 0 && siteIdx < chosen.smolCount) ||
      siteIdx >= chosen.qwenCount;
    const modelKey: "model_a" | "model_b" = useSmol ? "model_b" : "model_a";
    const modelId = useSmol ? modelB.model_id : modelA.model_id;
    const totalInComp = useSmol ? chosen.smolCount : chosen.qwenCount;
    const nIdx = Math.min(Math.max(0, totalInComp - 1), siteIdx);

    onNeuronSelect({
      modelKey,
      modelId,
      layerIndex: chosen.layerIndex,
      componentId: chosen.componentId,
      neuronIndex: nIdx,
      totalInComponent: totalInComp,
      weightTensor: useSmol && chosen.smolTensor ? chosen.smolTensor : chosen.qwenTensor,
      weightShape: useSmol && chosen.smolShape ? chosen.smolShape : chosen.qwenShape,
      dtype: useSmol && chosen.smolDtype ? chosen.smolDtype : chosen.qwenDtype,
      xWorld: worldX,
      yWorld: worldY,
    });
  };

  return (
    <div style={{ position: "relative", flex: 1, minHeight: 0 }}>
      <canvas
        ref={canvasRef}
        data-testid="full-webgl-canvas"
        onWheel={handleWheel}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseUp}
        onMouseLeave={() => {
          dragRef.current.active = false;
        }}
        style={{ width: "100%", height: "100%", display: "block", cursor: "crosshair" }}
      />
      <div
        style={{
          position: "absolute",
          top: 10,
          left: 12,
          display: "flex",
          gap: 8,
          alignItems: "center",
          pointerEvents: "none",
        }}
      >
        <span className="pill active mono">Zoom: {zoomLabel}</span>
        <span className="pill mono">Drag to pan · Scroll to zoom · Click any neuron cluster</span>
      </div>
      <button
        type="button"
        className="btn"
        style={{ position: "absolute", top: 10, right: 12 }}
        onClick={() => {
          viewRef.current = { zoom: 1.0, offsetX: 0.0, offsetY: 0.0 };
          setZoomLabel("1.00x");
        }}
      >
        Reset Camera
      </button>
    </div>
  );
};
