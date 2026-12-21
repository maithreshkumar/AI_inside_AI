import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Background,
  Controls,
  MarkerType,
  MiniMap,
  ReactFlow,
  type Edge,
  type Node,
  type ReactFlowInstance,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Pause, Play, Radio, RotateCcw } from "lucide-react";
import { useTelemetrySocket } from "../hooks/useTelemetrySocket";
import { ApiClientError, systemApi } from "../services/api";
import type {
  HookRecord,
  IntegrationCategory,
  VisualizerArchitectureResponse,
  VisualizerSnapshot,
  WeightDiffReport,
} from "../types/system";

function drawActivationHeatmap(canvas: HTMLCanvasElement | null, record: HookRecord | null) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#0b0f17";
  ctx.fillRect(0, 0, width, height);

  if (!record || record.sampled_last_token_values.length === 0) {
    ctx.fillStyle = "#8fa1bf";
    ctx.font = "12px monospace";
    ctx.fillText("IDLE — No live PyTorch forward-hook activation captured for this layer yet.", 14, height / 2);
    return;
  }

  const vals = record.sampled_last_token_values;
  const maxAbs = Math.max(1e-4, ...vals.map((v) => Math.abs(v)));
  const cellW = Math.max(8, Math.floor((width - 24) / vals.length));
  const barY = 18;
  const barH = height - 42;

  vals.forEach((v, idx) => {
    const norm = Math.min(1.0, Math.abs(v) / maxAbs);
    const x = 12 + idx * cellW;
    ctx.fillStyle =
      v >= 0 ? `rgba(56, 189, 248, ${0.22 + 0.78 * norm})` : `rgba(251, 113, 133, ${0.22 + 0.78 * norm})`;
    ctx.fillRect(x, barY, Math.max(4, cellW - 2), barH);
  });

  ctx.fillStyle = "#e6edf7";
  ctx.font = "11px monospace";
  ctx.fillText(
    `${record.module_name} | ${JSON.stringify(record.shape)} | L2=${record.l2_norm} | mean=${record.mean} | std=${record.std}`,
    12,
    height - 8
  );
}

export function VisualizerPage() {
  const { connState, latestFrame, executionEvents, isStale, wsError } = useTelemetrySocket(true);

  const [category, setCategory] = useState<IntegrationCategory>("HOST_WEIGHT_ONLY_SMOLLM2");
  const [modelOverride, setModelOverride] = useState<string>("");
  const [precision, setPrecision] = useState<"bf16" | "fp32">("bf16");
  const [diffSource, setDiffSource] = useState<"auto" | "runtime" | "saved_artifact">("auto");
  const [snapshot, setSnapshot] = useState<VisualizerSnapshot | null>(null);
  const [archCatalog, setArchCatalog] = useState<VisualizerArchitectureResponse | null>(null);
  const [weightDiff, setWeightDiff] = useState<WeightDiffReport | null>(null);
  const [selectedLayerIdx, setSelectedLayerIdx] = useState<number>(31);
  const [paused, setPaused] = useState<boolean>(false);
  const [speedMultiplier, setSpeedMultiplier] = useState<number>(1);
  const [pulseLayerIdx, setPulseLayerIdx] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);

  const flowRef = useRef<ReactFlowInstance | null>(null);
  const attnCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mlpCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const seenEventRef = useRef<number>(0);

  const loadAll = useCallback(async () => {
    setError(null);
    try {
      const [snap, arch, wd] = await Promise.all([
        systemApi.getVisualizerSnapshot(category, modelOverride || undefined, precision, diffSource),
        systemApi.getVisualizerArchitecture(),
        systemApi.getWeightDifferences(category, precision, diffSource),
      ]);
      setSnapshot(snap);
      setArchCatalog(arch);
      setWeightDiff(snap.weight_diff_report ?? wd);
      const maxIdx = Math.max(0, (snap.level3_parameter_status?.length ?? 32) - 1);
      setSelectedLayerIdx((prev) => (prev > maxIdx ? maxIdx : prev));
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Failed to load visualizer telemetry");
    }
  }, [category, modelOverride, precision, diffSource]);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // Refresh & animate real propagation strictly when a NEW forward-pass event arrives over WebSocket
  useEffect(() => {
    if (paused) return;
    const evId = latestFrame?.last_execution?.event_id ?? 0;
    if (evId > seenEventRef.current) {
      seenEventRef.current = evId;
      void loadAll();
    }
  }, [latestFrame?.last_execution?.event_id, paused, loadAll]);

  // Real-event propagation wave across layers (never runs when idle or paused)
  useEffect(() => {
    if (paused || !snapshot?.has_live_hook_telemetry || !snapshot.execution_event_id) {
      return;
    }
    const totalLayers = snapshot.level3_parameter_status.length;
    if (totalLayers <= 0) return;

    let step = 0;
    const stepDelayMs = Math.max(20, Math.round(65 / speedMultiplier));
    const timer = window.setInterval(() => {
      if (step >= totalLayers) {
        setPulseLayerIdx(null);
        window.clearInterval(timer);
        return;
      }
      setPulseLayerIdx(step);
      step += 1;
    }, stepDelayMs);
    return () => window.clearInterval(timer);
  }, [paused, snapshot?.has_live_hook_telemetry, snapshot?.execution_event_id, snapshot?.level3_parameter_status.length, speedMultiplier]);

  const { nodes, edges } = useMemo(() => {
    if (!snapshot) return { nodes: [] as Node[], edges: [] as Edge[] };
    const cols = 6;
    const flowNodes: Node[] = snapshot.level1_graph.nodes.map((n, idx) => {
      const col = idx % cols;
      const row = Math.floor(idx / cols);
      const isSelected = n.layer_index === selectedLayerIdx;
      const isPulsing = pulseLayerIdx !== null && n.layer_index === pulseLayerIdx;
      const borderColor = isPulsing
        ? "#38bdf8"
        : n.is_modified_host_layer
          ? "#fbbf24"
          : n.kind === "hidden_subsystem"
            ? "#34d399"
            : isSelected
              ? "#38bdf8"
              : "#263248";

      const hasNorms = n.attn_l2_norm != null || n.mlp_l2_norm != null;
      const statusDot = hasNorms ? "●" : "○";
      return {
        id: n.id,
        position: { x: col * 215, y: row * 112 },
        data: {
          label: `${statusDot} ${n.label}${n.mlp_l2_norm != null ? `\nAttn ${n.attn_l2_norm?.toFixed(1) ?? "—"} | MLP ${n.mlp_l2_norm.toFixed(1)}` : n.dims ? `\n${n.dims}` : ""}`,
        },
        style: {
          background: isPulsing ? "#0e2b45" : isSelected ? "#192235" : "#121826",
          color: "#e6edf7",
          border: `2px solid ${borderColor}`,
          borderRadius: 10,
          boxShadow: isPulsing ? "0 0 12px rgba(56,189,248,0.55)" : undefined,
          fontSize: 11,
          width: 192,
          padding: 8,
          whiteSpace: "pre-line",
        },
      };
    });

    const flowEdges: Edge[] = snapshot.level1_graph.edges.map((e, idx) => {
      const isAnimating = !paused && pulseLayerIdx !== null && idx === pulseLayerIdx;
      return {
        id: e.id,
        source: e.source,
        target: e.target,
        animated: isAnimating || Boolean(e.active && !paused && pulseLayerIdx !== null),
        markerEnd: { type: MarkerType.ArrowClosed, color: isAnimating ? "#34d399" : "#38bdf8" },
        style: { stroke: isAnimating ? "#34d399" : e.active ? "#38bdf8" : "#3b4c6b" },
      };
    });

    return { nodes: flowNodes, edges: flowEdges };
  }, [snapshot, selectedLayerIdx, pulseLayerIdx, paused]);

  const selectedHeatmap = snapshot?.level2_layer_heatmaps.find((l) => l.layer_index === selectedLayerIdx);
  const selectedDiff = snapshot?.level3_parameter_status[selectedLayerIdx];

  useEffect(() => {
    drawActivationHeatmap(attnCanvasRef.current, selectedHeatmap?.attn ?? null);
    drawActivationHeatmap(mlpCanvasRef.current, selectedHeatmap?.mlp ?? null);
  }, [selectedHeatmap, selectedLayerIdx, snapshot]);

  const handleResetView = () => {
    setPulseLayerIdx(null);
    flowRef.current?.fitView({ padding: 0.18 });
  };

  const handleClearTelemetry = async () => {
    try {
      await systemApi.clearVisualizerTelemetry();
      setPulseLayerIdx(null);
      await loadAll();
    } catch (err) {
      setError(err instanceof ApiClientError ? err.message : "Failed to clear telemetry cache");
    }
  };

  return (
    <section>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 12 }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>Three-Level Neural Network Visualizer</h1>
          <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
            Strictly separates <strong style={{ color: "var(--accent-cyan)" }}>Activations</strong> (forward hooks),{" "}
            <strong style={{ color: "var(--text-primary)" }}>Weights</strong> (static during inference), and{" "}
            <strong style={{ color: "var(--accent-amber)" }}>Verified Weight Differences</strong>. Zero synthetic activity when idle.
          </p>
        </div>

        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          <span className={`badge ${connState === "connected" ? "ok" : connState === "reconnecting" ? "warn" : "err"}`}>
            <Radio size={11} style={{ verticalAlign: "middle", marginRight: 5 }} />
            WS: {connState}
            {isStale ? " (STALE)" : ""}
          </span>
          <select
            aria-label="Inspect model architecture"
            className="select"
            value={modelOverride}
            onChange={(e) => setModelOverride(e.target.value)}
          >
            <option value="">Active Runtime ({latestFrame?.swap_status?.active_model_id ?? "Model A Lazy"})</option>
            <option value="model_a">Qwen/Qwen2.5-3B-Instruct (36L, d=2048)</option>
            <option value="model_b">HuggingFaceTB/SmolLM2-360M-Instruct (32L, d=960)</option>
          </select>
          <select
            aria-label="Integration category"
            className="select"
            value={category}
            onChange={(e) => setCategory(e.target.value as IntegrationCategory)}
          >
            <option value="HOST_WEIGHT_ONLY_SMOLLM2">HOST_WEIGHT_ONLY_SMOLLM2</option>
            <option value="HOST_ARCH_EXTENDED_SMOLLM2">HOST_ARCH_EXTENDED_SMOLLM2</option>
            <option value="STANDALONE_FALLBACK">STANDALONE_FALLBACK</option>
          </select>
          <select
            aria-label="Precision"
            className="select"
            value={precision}
            onChange={(e) => setPrecision(e.target.value as "bf16" | "fp32")}
          >
            <option value="bf16">BF16</option>
            <option value="fp32">FP32</option>
          </select>
          <select
            aria-label="Weight diff provenance source"
            className="select"
            value={diffSource}
            onChange={(e) => setDiffSource(e.target.value as "auto" | "runtime" | "saved_artifact")}
          >
            <option value="auto">Diff Source: Auto (Match Run)</option>
            <option value="runtime">Diff Source: Live Patched Runtime Only</option>
            <option value="saved_artifact">Diff Source: Saved Phase 7 Artifact</option>
          </select>
        </div>
      </div>

      <div className="card" style={{ marginTop: 12, display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center" }}>
          <button type="button" className="btn" onClick={() => setPaused((p) => !p)}>
            {paused ? <Play size={13} style={{ verticalAlign: "middle", marginRight: 4 }} /> : <Pause size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />}
            {paused ? "Resume Telemetry" : "Pause Telemetry"}
          </button>
          <button type="button" className="btn" onClick={handleResetView}>
            <RotateCcw size={13} style={{ verticalAlign: "middle", marginRight: 4 }} />
            Reset View
          </button>
          <select
            aria-label="Playback speed"
            className="select"
            value={String(speedMultiplier)}
            onChange={(e) => setSpeedMultiplier(Number(e.target.value))}
          >
            <option value="0.5">0.5x Speed</option>
            <option value="1">1.0x Speed</option>
            <option value="2">2.0x Speed</option>
          </select>
          <button type="button" className="btn primary" onClick={() => void loadAll()}>
            Refresh Snapshot
          </button>
          <button type="button" className="btn" onClick={() => void handleClearTelemetry()}>
            Clear Stale Telemetry
          </button>
        </div>
        <div className="mono" style={{ fontSize: 12, color: "var(--text-muted)" }}>
          VRAM: {latestFrame?.gpu ? `${latestFrame.gpu.torch_allocated_mib} / ${latestFrame.gpu.total_vram_mib} MiB` : "CPU/Idle"} |
          RAM RSS: {latestFrame?.ram ? `${latestFrame.ram.process_rss_mib} MiB` : "—"} |
          Exec Event #{snapshot?.execution_event_id ?? 0}
        </div>
      </div>

      {(error || wsError) && (
        <div className="card" style={{ marginTop: 12 }}>
          <span className="badge err">{error ?? wsError}</span>
        </div>
      )}

      {snapshot && (
        <>
          <div className="card-grid">
            <div className="card">
              <h2>Runtime Execution &amp; Telemetry Provenance</h2>
              <div className="kv-row">
                <span>Inspected Network</span>
                <span className="mono">{snapshot.model_id}</span>
              </div>
              <div className="kv-row">
                <span>Model Resident in VRAM</span>
                <span className={`badge ${snapshot.is_model_loaded ? "ok" : "warn"}`}>
                  {snapshot.is_model_loaded ? "RESIDENT" : "UNLOADED_OR_OTHER_MODEL_ACTIVE"}
                </span>
              </div>
              <div className="kv-row">
                <span>Telemetry Attribution</span>
                <span className={`badge ${snapshot.has_live_hook_telemetry ? "ok" : "warn"}`}>
                  {snapshot.telemetry_status ??
                    (snapshot.has_live_hook_telemetry ? "LIVE_HOOKS_MATCHING_ORIGIN" : "IDLE_NO_FORWARD_PASS_YET")}
                </span>
              </div>
              <div className="kv-row">
                <span>Telemetry Origin / Executor</span>
                <span className="mono">
                  {snapshot.telemetry_origin_model_id ?? "none"} /{" "}
                  {snapshot.telemetry_executor_id ??
                    snapshot.telemetry_provenance?.action ??
                    snapshot.active_executor_id ??
                    "none"}
                </span>
              </div>
              <div className="kv-row">
                <span>Exec ID / Timestamp</span>
                <span className="mono">
                  #{snapshot.execution_event_id ?? 0} | {snapshot.execution_timestamp_utc ?? "—"}
                </span>
              </div>
            </div>

            <div className="card">
              <h2>Level 3 — Weight Difference Provenance ({precision.toUpperCase()})</h2>
              <div className="kv-row">
                <span>Provenance &amp; Status</span>
                <span
                  className={`badge ${
                    weightDiff?.provenance_mode === "LIVE_PATCHED_RUNTIME"
                      ? "ok"
                      : weightDiff?.available
                        ? "warn"
                        : weightDiff?.provenance_mode === "PRISTINE_UNMODIFIED_RUNTIME"
                          ? "ok"
                          : "warn"
                  }`}
                >
                  {weightDiff?.status_label ?? "NO VERIFIED WEIGHT DIFFERENCE AVAILABLE"}
                </span>
              </div>
              <div className="kv-row">
                <span>Provenance Mode / Resident Patch</span>
                <span className="mono">
                  {weightDiff?.provenance_mode ?? "—"} | resident_patched={String(Boolean(weightDiff?.resident_model_patched))}
                </span>
              </div>
              {weightDiff?.available ? (
                <>
                  <div className="kv-row">
                    <span>Target Slice Changed (128n/L)</span>
                    <span className="mono">
                      {weightDiff.total_changed_params.toLocaleString()} /{" "}
                      {(weightDiff.target_slice_params ?? weightDiff.total_compared_params).toLocaleString()} (
                      {weightDiff.slice_pct_changed ?? weightDiff.pct_changed}% of slice)
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>Full Model Changed / Out-of-Slice</span>
                    <span className="mono">
                      {weightDiff.full_model_pct_changed ?? weightDiff.pct_changed_of_full_model ?? "—"}% of{" "}
                      {(weightDiff.total_model_params ?? 361821120).toLocaleString()} | Out-of-slice:{" "}
                      {weightDiff.full_model_invariance_verified
                        ? `${weightDiff.out_of_slice_changed_params ?? 0} changed (VERIFIED)`
                        : "UNVERIFIED"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>L2 / Max |ΔW| / Slice Precision Zeros</span>
                    <span className="mono">
                      {weightDiff.l2_diff} | {weightDiff.max_abs_diff} |{" "}
                      {weightDiff.precision_conversion_zeros ?? "—"}
                    </span>
                  </div>
                  <div className="kv-row">
                    <span>Modified Layers / SHA-256</span>
                    <span className="mono">
                      [{weightDiff.modified_layers.join(", ")}] | {String(weightDiff.artifact_sha256 ?? "").slice(0, 12)}…
                    </span>
                  </div>
                  <p style={{ margin: "6px 0 0", fontSize: 11, color: "var(--text-muted)" }}>
                    {weightDiff.notes}
                  </p>
                </>
              ) : (
                <p style={{ margin: "8px 0 0", fontSize: 12, color: "var(--text-muted)" }}>
                  {weightDiff?.notes ?? "NO VERIFIED WEIGHT DIFFERENCE AVAILABLE"}
                </p>
              )}
            </div>
          </div>

          <div className="card" style={{ marginTop: 12 }}>
            <h2>Cryptographic Gate &amp; Trusted Computing Boundary (Real Backend State)</h2>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(240px, 1fr))", gap: 12 }}>
              <div className="kv-row">
                <span>Active Runtime Model / Lifecycle</span>
                <span className="mono">
                  {latestFrame?.swap_status?.active_role ?? "idle"} ({snapshot.lifecycle_state})
                </span>
              </div>
              <div className="kv-row">
                <span>Gate Classification</span>
                <span className={`badge ${snapshot.gate_status?.external_oracle_involved ? "warn" : "ok"}`}>
                  {snapshot.gate_status?.gate_classification_short ?? "—"} ({snapshot.gate_status?.gate_type ?? "—"})
                </span>
              </div>
              <div className="kv-row">
                <span>Verification / Failure-Tag ⊥</span>
                <span className={`badge ${snapshot.gate_status?.failure_tag_activated ? "err" : snapshot.gate_status?.verification_status === "VERIFIED_PASS" ? "ok" : "warn"}`}>
                  {snapshot.gate_status?.verification_status ?? "IDLE"}
                  {snapshot.gate_status?.failure_tag_activated ? " (⊥ Suppressed)" : ""}
                </span>
              </div>
              <div className="kv-row">
                <span>Keccak / Key Input / Tag / Crypto Latency</span>
                <span className="mono">
                  {snapshot.gate_status?.keccak_permutation ?? "—"} | {snapshot.gate_status?.trigger_entropy_bits ?? "—"}b input key / {snapshot.gate_status?.failure_tag_bits ?? "—"}b tag
                  {snapshot.gate_status?.crypto_gate_ms != null ? ` (${snapshot.gate_status.crypto_gate_ms} ms)` : ""}
                </span>
              </div>
              <div className="kv-row">
                <span>At-Rest AEAD Artifact &amp; DPAPI Status</span>
                <span
                  className={`badge ${
                    snapshot.gate_status?.artifact_security?.aead_authenticated &&
                    snapshot.gate_status?.artifact_security?.auth_status === "AUTH_VERIFIED"
                      ? "ok"
                      : ["AUTH_FAILED", "KEY_UNAVAILABLE", "REVOKED", "REPLAY_REJECTED", "LEGACY_UNAUTHENTICATED"].includes(
                            snapshot.gate_status?.artifact_security?.auth_status ?? ""
                          )
                        ? "err"
                        : "warn"
                  }`}
                >
                  {snapshot.gate_status?.artifact_security?.auth_status ?? "IDLE"} |{" "}
                  {snapshot.gate_status?.artifact_security?.encryption_algorithm ?? "—"} |{" "}
                  {snapshot.gate_status?.artifact_security?.artifact_format_version ?? "—"} |{" "}
                  {snapshot.gate_status?.artifact_security?.dpapi_protected ? "DPAPI_KEY" : "NO_DPAPI"}
                  {snapshot.gate_status?.artifact_security?.precision
                    ? ` (${snapshot.gate_status.artifact_security.precision.toUpperCase()})`
                    : ""}
                </span>
              </div>
            </div>
            {snapshot.gate_status?.trusted_boundary_note && (
              <p style={{ margin: "8px 0 0", fontSize: 12, color: "var(--text-muted)" }}>
                <strong>Trusted Boundary:</strong> {snapshot.gate_status.trusted_boundary_note}
              </p>
            )}
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <h2>Level 1 — Interactive Transformer Graph ({snapshot.level3_parameter_status.length} Decoder Blocks) — Click Any Block</h2>
            <div style={{ height: 470, border: "1px solid var(--border-subtle)", borderRadius: 8 }}>
              <ReactFlow
                nodes={nodes}
                edges={edges}
                fitView
                fitViewOptions={{ padding: 0.18 }}
                nodesDraggable={false}
                nodesConnectable={false}
                onInit={(inst) => {
                  flowRef.current = inst;
                }}
                onNodeClick={(_evt, node) => {
                  const match = node.id.match(/^block_(\d+)$/);
                  if (match) setSelectedLayerIdx(Number(match[1]));
                }}
              >
                <MiniMap style={{ background: "#121826" }} nodeColor="#38bdf8" />
                <Controls />
                <Background color="#1e293b" gap={20} />
              </ReactFlow>
            </div>
          </div>

          <div className="card-grid">
            <div className="card">
              <h2>Level 2 — Block {selectedLayerIdx} Attention Activations (Inference-Time)</h2>
              <canvas ref={attnCanvasRef} width={540} height={115} style={{ width: "100%", borderRadius: 6 }} />
              {selectedHeatmap?.attn && (
                <p className="mono" style={{ fontSize: 11, color: "var(--text-muted)", margin: "6px 0 0" }}>
                  Sampled last-token slice (32 neurons max) | max|x|={selectedHeatmap.attn.max_abs}
                </p>
              )}
            </div>
            <div className="card">
              <h2>Level 2 — Block {selectedLayerIdx} SwiGLU MLP Activations (Inference-Time)</h2>
              <canvas ref={mlpCanvasRef} width={540} height={115} style={{ width: "100%", borderRadius: 6 }} />
              {selectedHeatmap?.norm && (
                <p className="mono" style={{ fontSize: 11, color: "var(--text-muted)", margin: "6px 0 0" }}>
                  Input RMSNorm L2={selectedHeatmap.norm.l2_norm} | max|x|={selectedHeatmap.norm.max_abs}
                </p>
              )}
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <h2>Level 3 — Block {selectedLayerIdx} Parameter &amp; Before/After Tensor Inspection</h2>
            <div className="kv-row">
              <span>Block Weight Status</span>
              <span className="mono">{selectedDiff?.weight_status ?? "NO VERIFIED WEIGHT DIFFERENCE AVAILABLE"}</span>
            </div>
            <div className="kv-row">
              <span>Measured Layer ΔW L2 / Max |ΔW|</span>
              <span className="mono">
                {selectedDiff?.frozen_weight_delta_l2 !== null && selectedDiff?.frozen_weight_delta_l2 !== undefined
                  ? `${selectedDiff.frozen_weight_delta_l2} (max ${selectedDiff.max_abs_diff ?? 0})`
                  : "NO VERIFIED WEIGHT DIFFERENCE AVAILABLE"}
              </span>
            </div>
            {selectedDiff?.tensors && selectedDiff.tensors.length > 0 && (
              <table className="data-table" style={{ marginTop: 10 }}>
                <thead>
                  <tr>
                    <th>Tensor</th>
                    <th>Slice Shape</th>
                    <th>Changed / Compared</th>
                    <th>L2 / Max |Δ|</th>
                    <th>Sampled Before → After</th>
                  </tr>
                </thead>
                <tbody>
                  {selectedDiff.tensors.map((tinfo) => (
                    <tr key={tinfo.tensor_name}>
                      <td className="mono">{tinfo.tensor_name}</td>
                      <td className="mono">{JSON.stringify(tinfo.shape)}</td>
                      <td className="mono">
                        {tinfo.changed_params.toLocaleString()} / {tinfo.compared_params.toLocaleString()} ({tinfo.pct_changed}%)
                      </td>
                      <td className="mono">
                        {tinfo.l2_diff} / {tinfo.max_abs_diff}
                      </td>
                      <td className="mono" style={{ fontSize: 11 }}>
                        [{tinfo.sampled_before.slice(0, 3).join(", ")}] → [{tinfo.sampled_after.slice(0, 3).join(", ")}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>

          {archCatalog && (
            <div className="card" style={{ marginTop: 16 }}>
              <h2>Model Architecture Comparison (Benchmark vs Live Status)</h2>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model / Subsystem</th>
                    <th>Role</th>
                    <th>Layers / Hidden / FFN</th>
                    <th>Heads (Q/KV)</th>
                    <th>Params / Precision</th>
                    <th>Runtime Status</th>
                  </tr>
                </thead>
                <tbody>
                  {archCatalog.models.map((m) => (
                    <tr key={m.model_id}>
                      <td className="mono">{m.model_id}</td>
                      <td>{m.role}</td>
                      <td className="mono">
                        {m.num_layers}L / {m.hidden_size ?? "—"} / {m.intermediate_size ?? "—"}
                      </td>
                      <td className="mono">
                        {m.num_attention_heads} / {m.num_key_value_heads}
                      </td>
                      <td className="mono">
                        {m.approx_loaded_params.toLocaleString()} ({m.quantization})
                      </td>
                      <td>
                        <span className={`badge ${m.active_now ? "ok" : "warn"}`}>
                          {m.active_now ? "ACTIVE_NOW" : "STANDBY_BENCHMARK"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {executionEvents.length > 0 && (
            <div className="card" style={{ marginTop: 16 }}>
              <h2>Live WebSocket Execution Event Feed (Last {executionEvents.length})</h2>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Action</th>
                    <th>Target</th>
                    <th>Model / Executor</th>
                    <th>Latency</th>
                    <th>Hooks</th>
                  </tr>
                </thead>
                <tbody>
                  {executionEvents.map((ev) => (
                    <tr key={ev.event_id}>
                      <td className="mono">{ev.event_id}</td>
                      <td className="mono">{ev.action}</td>
                      <td className="mono">{ev.routed_target}</td>
                      <td className="mono">{ev.executor_id ?? ev.model_id ?? "—"}</td>
                      <td className="mono">{ev.latency_ms != null ? `${ev.latency_ms} ms` : "—"}</td>
                      <td className="mono">{ev.hook_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </>
      )}
    </section>
  );
}
