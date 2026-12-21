import { useEffect, useRef, useState } from "react";
import type {
  ComponentSpec,
  ConnectionItem,
  DecoderLayerSpec,
  ModelArchitectureOverview,
  NeuronItem,
  RuntimeActiveTarget,
} from "../types";

interface ScalableDiagramProps {
  modelA: ModelArchitectureOverview;
  modelB: ModelArchitectureOverview;
  runtimeActive: RuntimeActiveTarget;
  inspectedModelKey: "model_a" | "model_b";
  expandedLayer: DecoderLayerSpec | null;
  selectedComponentId: string;
  neurons: NeuronItem[];
  connections: ConnectionItem[];
  selectedNeuron: NeuronItem | null;
  selectedConnection: ConnectionItem | null;
  onSelectModelLayer: (modelKey: "model_a" | "model_b", layerIdx: number) => void;
  onSelectComponent: (componentId: string) => void;
  onSelectNeuron: (n: NeuronItem) => void;
  onSelectConnection: (c: ConnectionItem) => void;
  onMetrics: (m: { renderedNeurons: number; renderedConnections: number; renderMs: number }) => void;
}

interface HitCircle {
  x: number;
  y: number;
  r: number;
  kind: "layer" | "component" | "neuron";
  modelKey?: "model_a" | "model_b";
  layerIdx?: number;
  componentId?: string;
  neuron?: NeuronItem;
}

interface HitEdge {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  connection: ConnectionItem;
}

export function ScalableDiagram({
  modelA,
  modelB,
  runtimeActive,
  inspectedModelKey,
  expandedLayer,
  selectedComponentId,
  neurons,
  connections,
  selectedNeuron,
  selectedConnection,
  onSelectModelLayer,
  onSelectComponent,
  onSelectNeuron,
  onSelectConnection,
  onMetrics,
}: ScalableDiagramProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hitsRef = useRef<{ circles: HitCircle[]; edges: HitEdge[] }>({ circles: [], edges: [] });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [blend, setBlend] = useState({ qwen: 0.55, smol: 0.55 });
  const animRef = useRef<{ qwen: number; smol: number; raf: number }>({ qwen: 0.55, smol: 0.55, raf: 0 });
  const dragRef = useRef<{ active: boolean; x: number; y: number; moved: boolean }>({
    active: false,
    x: 0,
    y: 0,
    moved: false,
  });

  // Smooth damped transition when backend execution switches between Model A and Model B
  useEffect(() => {
    const targetQwen = runtimeActive === "model_a" ? 1.0 : runtimeActive === "uninitialized" ? 0.55 : 0.22;
    const targetSmol = runtimeActive === "model_b" ? 1.0 : runtimeActive === "uninitialized" ? 0.55 : 0.22;

    let stopped = false;
    const step = () => {
      if (stopped) return;
      const dq = targetQwen - animRef.current.qwen;
      const ds = targetSmol - animRef.current.smol;
      if (Math.abs(dq) < 0.015 && Math.abs(ds) < 0.015) {
        animRef.current.qwen = targetQwen;
        animRef.current.smol = targetSmol;
        setBlend({ qwen: targetQwen, smol: targetSmol });
        return;
      }
      animRef.current.qwen += dq * 0.22;
      animRef.current.smol += ds * 0.22;
      setBlend({ qwen: animRef.current.qwen, smol: animRef.current.smol });
      animRef.current.raf = requestAnimationFrame(step);
    };
    animRef.current.raf = requestAnimationFrame(step);
    return () => {
      stopped = true;
      cancelAnimationFrame(animRef.current.raf);
    };
  }, [runtimeActive]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const parent = canvas.parentElement;
    if (!parent) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(640, parent.clientWidth);
    const height = Math.max(460, parent.clientHeight);
    canvas.width = Math.floor(width * dpr);
    canvas.height = Math.floor(height * dpr);
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const t0 = performance.now();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.save();
    ctx.translate(pan.x, pan.y);
    ctx.scale(zoom, zoom);

    const circles: HitCircle[] = [];
    const hitEdges: HitEdge[] = [];
    let renderedNeurons = 0;
    let renderedConns = 0;

    if (!expandedLayer) {
      // SINGLE CONTINUOUS UNIFIED NETWORK COMPOSITION (zero vertical stacking):
      // Embed -> 36 transformer columns (L0..L31 mapped to both Qwen & SmolLM2; L32..L35 Qwen-only) -> Norm -> Head
      const totalBlocks = modelA.layers.length; // 36
      const cols = totalBlocks + 3; // Embed + 36L + Norm + Head = 39 cols
      const marginX = 36;
      const stepX = Math.max(15, (width - marginX * 2) / Math.max(1, cols - 1));
      const nodesPerColumn = 8; // Original approved circular node count per column
      const centerY = height / 2 - 8;
      const colSpanY = Math.min(height - 135, 340);

      // SmolLM2 occupies lower 4 of 8 representative channel rows in L0..L31 (reflecting 960/2048 & 2560/11008 compact scale)
      const smolNodeCutoff = 4;

      interface UnifiedColMeta {
        pts: Array<{ x: number; y: number; inQwen: boolean; inSmol: boolean; active: boolean }>;
        layerIdx: number;
        colName: string;
        tensorNameA: string;
        tensorNameB: string | null;
        shapeA: number[];
        shapeB: number[] | null;
      }

      const colMeta: UnifiedColMeta[] = [];

      const drawUnifiedColumn = (
        colIdx: number,
        label: string,
        sublabel: string,
        colName: string,
        layerIdx: number,
        tensorNameA: string,
        tensorNameB: string | null,
        shapeA: number[],
        shapeB: number[] | null,
        hasSmol: boolean,
        tintQwen: string,
        tintSmol: string
      ) => {
        const cx = marginX + colIdx * stepX;
        const pts: UnifiedColMeta["pts"] = [];

        const smolActive = runtimeActive === "model_b" && hasSmol;
        const qwenActive = runtimeActive === "model_a";
        const idleMode = runtimeActive === "uninitialized";
        const anyColActive = qwenActive || smolActive;

        // Subtle column bounding band
        ctx.fillStyle = anyColActive ? "rgba(56, 189, 248, 0.07)" : "rgba(148, 163, 184, 0.025)";
        ctx.fillRect(cx - 8, centerY - colSpanY / 2 - 12, 16, colSpanY + 24);

        const colActivity = qwenActive
          ? blend.qwen
          : smolActive
            ? blend.smol
            : idleMode
              ? 0.6
              : blend.qwen;

        if (colIdx === 0 || colIdx === cols - 1 || (layerIdx >= 0 && (layerIdx % 4 === 0 || layerIdx === totalBlocks - 1))) {
          ctx.fillStyle = `rgba(230, 237, 247, ${0.35 + 0.62 * colActivity})`;
          ctx.font = "10px monospace";
          ctx.textAlign = "center";
          ctx.fillText(label, cx, centerY - colSpanY / 2 - 20);
          ctx.fillStyle = `rgba(147, 161, 186, ${0.3 + 0.58 * colActivity})`;
          ctx.fillText(sublabel, cx, centerY + colSpanY / 2 + 24);
        }

        for (let r = 0; r < nodesPerColumn; r += 1) {
          const frac = r / Math.max(1, nodesPerColumn - 1);
          const cy = centerY - colSpanY / 2 + frac * colSpanY;
          const inQwen = true;
          const inSmol = hasSmol && r >= nodesPerColumn - smolNodeCutoff;
          const nodeActive = (qwenActive && inQwen) || (smolActive && inSmol);
          const nodeActScalar = nodeActive ? Math.max(blend.qwen * (inQwen ? 1 : 0), blend.smol * (inSmol ? 1 : 0)) : idleMode ? 0.55 : 0.24;

          ctx.beginPath();
          ctx.arc(cx, cy, nodeActive ? 5.2 : 4.2, 0, Math.PI * 2);
          ctx.fillStyle = nodeActive
            ? smolActive
              ? tintSmol
              : tintQwen
            : `rgba(100, 116, 139, ${0.42 + 0.45 * nodeActScalar})`;
          ctx.globalAlpha = Math.max(0.28, nodeActScalar);
          ctx.fill();
          ctx.strokeStyle = nodeActive ? (smolActive ? "#a7f3d0" : "#e0f2fe") : "#475569";
          ctx.lineWidth = nodeActive ? 1.15 : 0.8;
          ctx.stroke();
          ctx.globalAlpha = 1;
          renderedNeurons += 1;

          if (layerIdx >= 0 && layerIdx < totalBlocks) {
            const targetKey: "model_a" | "model_b" =
              runtimeActive === "model_b" && layerIdx < modelB.layers.length && inSmol ? "model_b" : "model_a";
            circles.push({ x: cx, y: cy, r: 9, kind: "layer", modelKey: targetKey, layerIdx });
          }

          pts.push({ x: cx, y: cy, inQwen, inSmol, active: nodeActive });
        }

        colMeta.push({
          pts,
          layerIdx,
          colName,
          tensorNameA,
          tensorNameB,
          shapeA,
          shapeB,
        });
      };

      // Column 0: Embedding
      const embSub = runtimeActive === "model_b" ? `${modelB.dimensions.hidden_size}d` : `${modelA.dimensions.hidden_size}d`;
      drawUnifiedColumn(
        0,
        "Embed",
        embSub,
        "model.embed_tokens",
        -1,
        "model.embed_tokens.weight",
        "model.embed_tokens.weight",
        [modelA.dimensions.vocab_size, modelA.dimensions.hidden_size],
        [modelB.dimensions.vocab_size, modelB.dimensions.hidden_size],
        true,
        "#34d399",
        "#34d399"
      );

      // Columns 1..36: Unified L0..L35 decoder blocks
      for (let i = 0; i < totalBlocks; i += 1) {
        const layA = modelA.layers[i];
        const layB = i < modelB.layers.length ? modelB.layers[i] : null;
        const sub =
          runtimeActive === "model_b" && layB
            ? `${(layB.neuron_count / 1000).toFixed(1)}k`
            : `${(layA.neuron_count / 1000).toFixed(1)}k`;
        drawUnifiedColumn(
          i + 1,
          `L${layA.layer_index}`,
          sub,
          layA.layer_id,
          layA.layer_index,
          `${layA.layer_id}.mlp.down_proj.weight`,
          layB ? `${layB.layer_id}.mlp.down_proj.weight` : null,
          [modelA.dimensions.hidden_size, modelA.dimensions.intermediate_size],
          layB ? [modelB.dimensions.hidden_size, modelB.dimensions.intermediate_size] : null,
          layB !== null,
          "#38bdf8",
          "#34d399"
        );
      }

      // Column 37: Final Norm (occupied by whichever active model completes)
      drawUnifiedColumn(
        totalBlocks + 1,
        "Norm",
        runtimeActive === "model_b" ? `${modelB.dimensions.hidden_size}d` : `${modelA.dimensions.hidden_size}d`,
        "model.norm",
        totalBlocks,
        "model.norm.weight",
        "model.norm.weight",
        [modelA.dimensions.hidden_size],
        [modelB.dimensions.hidden_size],
        true,
        "#34d399",
        "#34d399"
      );

      // Column 38: LM Head
      drawUnifiedColumn(
        totalBlocks + 2,
        "Head",
        runtimeActive === "model_b"
          ? `${(modelB.dimensions.vocab_size / 1000).toFixed(0)}k`
          : `${(modelA.dimensions.vocab_size / 1000).toFixed(0)}k`,
        "lm_head",
        totalBlocks + 1,
        "model.embed_tokens.weight (tied)",
        "model.embed_tokens.weight (tied)",
        [modelA.dimensions.vocab_size, modelA.dimensions.hidden_size],
        [modelB.dimensions.vocab_size, modelB.dimensions.hidden_size],
        true,
        "#fbbf24",
        "#fbbf24"
      );

      // Enhanced weight-line brightness: draw active edges brightly + inactive/dimmed edges visibly behind neurons
      ctx.save();
      ctx.globalCompositeOperation = "destination-over";
      for (let c = 0; c < colMeta.length - 1; c += 1) {
        const srcMeta = colMeta[c];
        const dstMeta = colMeta[c + 1];

        for (let i = 0; i < srcMeta.pts.length; i += 1) {
          const sp = srcMeta.pts[i];
          for (let j = 0; j < dstMeta.pts.length; j += 1) {
            const dp = dstMeta.pts[j];
            // During SmolLM2 active execution: illuminate L0..L31 SmolLM2 edges (plus skip path from L31 to Norm/Head visually kept connected subtly), dim L32..L35 & non-SmolLM2 upper capacity
            const edgeInActiveSmol = runtimeActive === "model_b" && sp.inSmol && dp.inSmol;
            const edgeInActiveQwen = runtimeActive === "model_a" && sp.inQwen && dp.inQwen;
            const edgeActive = edgeInActiveSmol || edgeInActiveQwen;

            if (edgeActive) {
              ctx.strokeStyle =
                runtimeActive === "model_b"
                  ? `rgba(52, 211, 153, ${(0.56 + 0.16 * blend.smol).toFixed(3)})`
                  : `rgba(56, 189, 248, ${(0.54 + 0.16 * blend.qwen).toFixed(3)})`;
              ctx.lineWidth = 1.45;
            } else {
              // Keep inactive edges visibly rendered (not removed!) cleanly behind
              if ((i + j) % 2 !== 0 && runtimeActive !== "uninitialized") continue;
              ctx.strokeStyle =
                runtimeActive === "uninitialized"
                  ? "rgba(100, 116, 139, 0.34)"
                  : "rgba(100, 116, 139, 0.22)";
              ctx.lineWidth = 0.8;
            }

            ctx.beginPath();
            ctx.moveTo(sp.x, sp.y);
            ctx.lineTo(dp.x, dp.y);
            ctx.stroke();

            if (i === j || (i === nodesPerColumn - 1 && j === nodesPerColumn - 1)) {
              const belongsToSmol = sp.inSmol && dp.inSmol && srcMeta.tensorNameB !== null && dstMeta.tensorNameB !== null;
              const useSmolMeta = runtimeActive === "model_b" && belongsToSmol;
              hitEdges.push({
                x1: sp.x,
                y1: sp.y,
                x2: dp.x,
                y2: dp.y,
                connection: {
                  connection_id: `unified:${c}:${i}->${j}`,
                  source_neuron_id: `${srcMeta.colName}[ch:${i}]`,
                  source_index: i,
                  target_neuron_id: `${dstMeta.colName}[ch:${j}]`,
                  target_index: j,
                  weight_tensor: useSmolMeta ? (dstMeta.tensorNameB as string) : dstMeta.tensorNameA,
                  weight_available: false,
                  weight_value: null,
                  representation_kind: "ARCHITECTURE_FLOW_EDGE",
                  model_id: useSmolMeta ? modelB.model_id : modelA.model_id,
                  layer_index: Math.max(0, dstMeta.layerIdx),
                  weight_shape: useSmolMeta ? (dstMeta.shapeB ?? dstMeta.shapeA) : dstMeta.shapeA,
                  dtype: useSmolMeta ? modelB.quantization : modelA.quantization,
                  active_path: edgeActive,
                },
              });
            }
            renderedConns += 1;
          }
        }
      }
      ctx.restore();

      // Keccak-f[1600] crypto-gate indicator below Layer 31 inside the same single continuous canvas
      if (modelB.hidden_subsystem) {
        const gateVerified = runtimeActive === "model_b";
        const gx = marginX + modelB.layers.length * stepX;
        const gy = centerY + colSpanY / 2 + 52;
        ctx.beginPath();
        ctx.arc(gx, gy, 8.5, 0, Math.PI * 2);
        ctx.fillStyle = gateVerified ? "#34d399" : "rgba(71, 85, 105, 0.55)";
        ctx.fill();
        ctx.strokeStyle = gateVerified ? "#a7f3d0" : "#475569";
        ctx.lineWidth = 1.1;
        ctx.stroke();
        ctx.fillStyle = gateVerified ? "#e6edf7" : "#93a1ba";
        ctx.font = "10.5px monospace";
        ctx.textAlign = "center";
        ctx.fillText(`Keccak-f[1600] Gate (${gateVerified ? "VERIFIED" : "STANDBY"})`, gx, gy + 20);
      }
    } else {
      // EXPANDED LAYER DETAIL: Input Norm -> Q/K/V -> O -> Post Norm -> Gate/Up -> Down + Paginated Neurons & Weights
      const activeOverview = inspectedModelKey === "model_a" ? modelA : modelB;
      const isModelRuntimeActive = runtimeActive === inspectedModelKey;
      const alphaScale = isModelRuntimeActive ? 1.0 : runtimeActive === "uninitialized" ? 0.72 : 0.45;
      const comps: ComponentSpec[] = expandedLayer.components;
      const stages: Array<{ title: string; items: ComponentSpec[] }> = [
        { title: "In Norm", items: comps.filter((c) => c.component_id === "input_layernorm") },
        { title: "Attn Q/K/V", items: comps.filter((c) => c.component_id.startsWith("self_attn.") && !c.component_id.endsWith("o_proj")) },
        { title: "Attn Out", items: comps.filter((c) => c.component_id === "self_attn.o_proj") },
        { title: "Post Norm", items: comps.filter((c) => c.component_id === "post_attention_layernorm") },
        { title: "MLP Gate/Up", items: comps.filter((c) => c.component_id === "mlp.gate_proj" || c.component_id === "mlp.up_proj") },
        { title: "MLP Down", items: comps.filter((c) => c.component_id === "mlp.down_proj") },
      ];

      const leftW = Math.min(width * 0.52, 540);
      const stageX0 = 56;
      const stageStepX = (leftW - 80) / Math.max(1, stages.length - 1);
      const stagePts: Array<Array<{ x: number; y: number; comp: ComponentSpec }>> = [];

      stages.forEach((st, sIdx) => {
        const x = stageX0 + sIdx * stageStepX;
        const pts: Array<{ x: number; y: number; comp: ComponentSpec }> = [];
        ctx.fillStyle = "#93a1ba";
        ctx.font = "11px monospace";
        ctx.textAlign = "center";
        ctx.fillText(st.title, x, 34);

        const groupH = (height - 110) / Math.max(1, st.items.length);
        st.items.forEach((comp, cIdx) => {
          const yCenter = 66 + cIdx * groupH + groupH / 2;
          const isSel = comp.component_id === selectedComponentId;
          const r = isSel ? 17 : 13;
          ctx.beginPath();
          ctx.arc(x, yCenter, r, 0, Math.PI * 2);
          ctx.fillStyle = isSel
            ? "#0284c7"
            : comp.activation.captured && isModelRuntimeActive
              ? "#0f766e"
              : "#1e293b";
          ctx.globalAlpha = alphaScale;
          ctx.fill();
          ctx.strokeStyle = isSel ? "#38bdf8" : comp.activation.captured ? "#34d399" : "#475569";
          ctx.lineWidth = isSel ? 2.5 : 1.2;
          ctx.stroke();
          ctx.globalAlpha = 1;

          ctx.fillStyle = "#e6edf7";
          ctx.font = "10px monospace";
          ctx.fillText(comp.component_id.replace("self_attn.", "").replace("mlp.", ""), x, yCenter + r + 14);
          ctx.fillStyle = "#93a1ba";
          ctx.fillText(`${comp.out_features}n`, x, yCenter + r + 26);

          circles.push({ x, y: yCenter, r: r + 4, kind: "component", componentId: comp.component_id });
          pts.push({ x, y: yCenter, comp });
          renderedNeurons += 1;
        });
        stagePts.push(pts);
      });

      ctx.save();
      ctx.globalCompositeOperation = "destination-over";
      for (let s = 0; s < stagePts.length - 1; s += 1) {
        stagePts[s].forEach((a) => {
          stagePts[s + 1].forEach((b) => {
            const activeEdge = isModelRuntimeActive || a.comp.activation.captured || b.comp.activation.captured;
            ctx.strokeStyle = activeEdge ? "rgba(56, 189, 248, 0.72)" : "rgba(100, 116, 139, 0.34)";
            ctx.lineWidth = activeEdge ? 1.8 : 1.1;
            ctx.beginPath();
            ctx.moveTo(a.x, a.y);
            ctx.lineTo(b.x, b.y);
            ctx.stroke();
            renderedConns += 1;
          });
        });
      }
      ctx.restore();

      const rx0 = leftW + 40;
      const rw = Math.max(220, width - rx0 - 24);
      const srcColX = rx0 + 44;
      const dstColX = rx0 + rw - 44;

      ctx.fillStyle = "#e6edf7";
      ctx.font = "12px monospace";
      ctx.textAlign = "left";
      ctx.fillText(`${activeOverview.model_id.split("/").pop()} · L${expandedLayer.layer_index} · ${selectedComponentId}`, rx0, 34);

      const shownNeurons = neurons.slice(0, 24);
      const shownConns = connections.slice(0, 24);
      const nSpanY = height - 96;

      const dstCoords = new Map<number, { x: number; y: number }>();
      shownNeurons.forEach((n, idx) => {
        const y = 66 + (shownNeurons.length === 1 ? nSpanY / 2 : (idx / (shownNeurons.length - 1)) * nSpanY);
        dstCoords.set(n.neuron_index, { x: dstColX, y });
        const isSelN = selectedNeuron?.neuron_id === n.neuron_id;
        ctx.beginPath();
        ctx.arc(dstColX, y, isSelN ? 8 : 6, 0, Math.PI * 2);
        const fill = !n.activation_captured
          ? "#334155"
          : (n.activation_value ?? 0) >= 0
            ? "#38bdf8"
            : "#fb7185";
        ctx.fillStyle = fill;
        ctx.globalAlpha = alphaScale;
        ctx.fill();
        ctx.strokeStyle = isSelN ? "#ffffff" : "#64748b";
        ctx.lineWidth = isSelN ? 2 : 1;
        ctx.stroke();
        ctx.globalAlpha = 1;
        ctx.fillStyle = "#93a1ba";
        ctx.font = "10px monospace";
        ctx.textAlign = "left";
        ctx.fillText(`n${n.neuron_index}`, dstColX + 12, y + 3);
        circles.push({ x: dstColX, y, r: 9, kind: "neuron", neuron: n });
        renderedNeurons += 1;
      });

      const targetPt = (selectedNeuron && dstCoords.get(selectedNeuron.neuron_index)) || dstCoords.get(shownNeurons[0]?.neuron_index ?? 0);
      shownConns.forEach((c, idx) => {
        const sy = 66 + (shownConns.length === 1 ? nSpanY / 2 : (idx / (shownConns.length - 1)) * nSpanY);
        ctx.beginPath();
        ctx.arc(srcColX, sy, 4.5, 0, Math.PI * 2);
        ctx.fillStyle = "#475569";
        ctx.fill();
        ctx.fillStyle = "#64748b";
        ctx.font = "9px monospace";
        ctx.textAlign = "right";
        ctx.fillText(`s${c.source_index}`, srcColX - 8, sy + 3);
        if (targetPt) {
          const isSelC = selectedConnection?.connection_id === c.connection_id;
          ctx.strokeStyle = isSelC
            ? "#fbbf24"
            : c.weight_available && (c.weight_value ?? 0) >= 0
              ? "rgba(56, 189, 248, 0.80)"
              : c.weight_available
                ? "rgba(251, 113, 133, 0.80)"
                : isModelRuntimeActive
                  ? "rgba(56, 189, 248, 0.56)"
                  : "rgba(148, 163, 184, 0.34)";
          ctx.lineWidth = isSelC ? 2.5 : isModelRuntimeActive ? 1.35 : 0.95;
          ctx.beginPath();
          ctx.moveTo(srcColX, sy);
          ctx.lineTo(targetPt.x, targetPt.y);
          ctx.stroke();
          hitEdges.push({
            x1: srcColX,
            y1: sy,
            x2: targetPt.x,
            y2: targetPt.y,
            connection: {
              ...c,
              representation_kind: c.weight_available ? "INDIVIDUAL_SCALAR_WEIGHT" : "ARCHITECTURE_FLOW_EDGE",
              model_id: activeOverview.model_id,
              layer_index: expandedLayer.layer_index,
              dtype: activeOverview.quantization,
              active_path: isModelRuntimeActive,
            },
          });
          renderedConns += 1;
        }
      });
    }

    ctx.restore();
    hitsRef.current = { circles, edges: hitEdges };
    const renderMs = Number((performance.now() - t0).toFixed(2));
    onMetrics({ renderedNeurons, renderedConnections: renderedConns, renderMs });
  }, [
    modelA,
    modelB,
    runtimeActive,
    inspectedModelKey,
    expandedLayer,
    selectedComponentId,
    neurons,
    connections,
    selectedNeuron,
    selectedConnection,
    blend,
    zoom,
    pan,
    onMetrics,
  ]);

  const handleCanvasClick = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const wx = (clientX - rect.left - pan.x) / zoom;
    const wy = (clientY - rect.top - pan.y) / zoom;

    for (const c of hitsRef.current.circles) {
      const dist = Math.hypot(wx - c.x, wy - c.y);
      if (dist <= c.r) {
        if (c.kind === "layer" && c.layerIdx !== undefined && c.modelKey) {
          onSelectModelLayer(c.modelKey, c.layerIdx);
          return;
        }
        if (c.kind === "component" && c.componentId) {
          onSelectComponent(c.componentId);
          return;
        }
        if (c.kind === "neuron" && c.neuron) {
          onSelectNeuron(c.neuron);
          return;
        }
      }
    }

    for (const e of hitsRef.current.edges) {
      const dx = e.x2 - e.x1;
      const dy = e.y2 - e.y1;
      const lenSq = dx * dx + dy * dy;
      if (lenSq <= 0) continue;
      const t = Math.max(0, Math.min(1, ((wx - e.x1) * dx + (wy - e.y1) * dy) / lenSq));
      const px = e.x1 + t * dx;
      const py = e.y1 + t * dy;
      if (Math.hypot(wx - px, wy - py) <= 6) {
        onSelectConnection(e.connection);
        return;
      }
    }
  };

  return (
    <div style={{ position: "relative", flex: 1, overflow: "hidden" }}>
      <canvas
        ref={canvasRef}
        data-testid="scalable-unified-canvas"
        style={{ display: "block", cursor: dragRef.current.active ? "grabbing" : "pointer" }}
        onWheel={(e) => {
          e.preventDefault();
          const factor = e.deltaY < 0 ? 1.1 : 0.9;
          setZoom((z) => Math.max(0.45, Math.min(3.5, Number((z * factor).toFixed(2)))));
        }}
        onMouseDown={(e) => {
          dragRef.current = { active: true, x: e.clientX, y: e.clientY, moved: false };
        }}
        onMouseMove={(e) => {
          if (!dragRef.current.active) return;
          const dx = e.clientX - dragRef.current.x;
          const dy = e.clientY - dragRef.current.y;
          if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
          dragRef.current.x = e.clientX;
          dragRef.current.y = e.clientY;
          setPan((p) => ({ x: p.x + dx, y: p.y + dy }));
        }}
        onMouseUp={(e) => {
          const moved = dragRef.current.moved;
          dragRef.current.active = false;
          if (!moved) handleCanvasClick(e.clientX, e.clientY);
        }}
      />
      <div
        style={{
          position: "absolute",
          right: 14,
          bottom: 14,
          display: "flex",
          gap: 6,
          background: "rgba(18, 23, 34, 0.88)",
          padding: 6,
          borderRadius: 8,
          border: "1px solid var(--border)",
        }}
      >
        <button type="button" className="btn" onClick={() => setZoom((z) => Math.min(3.5, z + 0.25))}>
          +
        </button>
        <button type="button" className="btn" onClick={() => setZoom((z) => Math.max(0.45, z - 0.25))}>
          -
        </button>
        <button
          type="button"
          className="btn"
          onClick={() => {
            setZoom(1);
            setPan({ x: 0, y: 0 });
          }}
        >
          Reset
        </button>
      </div>
    </div>
  );
}
