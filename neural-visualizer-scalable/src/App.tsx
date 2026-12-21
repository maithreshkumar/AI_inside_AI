import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ArrowLeft, ChevronLeft, ChevronRight, ExternalLink, Layers, Radio } from "lucide-react";
import { ScalableDiagram } from "./components/ScalableDiagram";
import type {
  ConnectionItem,
  DecoderLayerSpec,
  ModelArchitectureOverview,
  NeuronItem,
  RuntimeActiveTarget,
  TelemetryFrame,
} from "./types";

function resolveRuntimeActiveModel(frame: TelemetryFrame | null): RuntimeActiveTarget {
  if (!frame) return "uninitialized";
  if (frame.lifecycle_state === "model_a_unavailable_safe_state") return "safe_state";
  const residentId = frame.swap_status?.active_model_id;
  if (residentId?.includes("SmolLM2")) return "model_b";
  if (frame.execution_stage === "verifying_crypto_gate") return "model_b";
  if (
    frame.lifecycle_state === "persistent_hidden_y" &&
    frame.last_execution?.model_id?.includes("SmolLM2")
  ) {
    return "model_b";
  }
  if (residentId?.includes("Qwen")) return "model_a";
  if (frame.lifecycle_state === "normal_model_a" && frame.last_execution?.model_id?.includes("Qwen")) {
    return "model_a";
  }
  return "uninitialized";
}

export default function App() {
  const [wsState, setWsState] = useState<"connecting" | "connected" | "reconnecting" | "disconnected">("connecting");
  const [frame, setFrame] = useState<TelemetryFrame | null>(null);
  const [catalog, setCatalog] = useState<ModelArchitectureOverview[]>([]);
  const [modelsMap, setModelsMap] = useState<{
    model_a: ModelArchitectureOverview | null;
    model_b: ModelArchitectureOverview | null;
  }>({ model_a: null, model_b: null });
  const [selectedModelKey, setSelectedModelKey] = useState<"model_a" | "model_b">("model_a");
  const [followRuntime, setFollowRuntime] = useState(true);
  const [expandedLayer, setExpandedLayer] = useState<DecoderLayerSpec | null>(null);
  const [selectedComponentId, setSelectedComponentId] = useState<string>("mlp.gate_proj");
  const [neuronOffset, setNeuronOffset] = useState(0);
  const [neurons, setNeurons] = useState<NeuronItem[]>([]);
  const [connections, setConnections] = useState<ConnectionItem[]>([]);
  const [weightStatus, setWeightStatus] = useState<string>("NOT_REQUESTED");
  const [selectedNeuron, setSelectedNeuron] = useState<NeuronItem | null>(null);
  const [selectedConnection, setSelectedConnection] = useState<ConnectionItem | null>(null);
  const [archLoadMs, setArchLoadMs] = useState<number>(0);
  const [renderMetrics, setRenderMetrics] = useState({ renderedNeurons: 0, renderedConnections: 0, renderMs: 0 });
  const [fps, setFps] = useState<number>(60);
  const [error, setError] = useState<string | null>(null);

  const lastEventIdRef = useRef<number>(-1);
  const followRuntimeRef = useRef(followRuntime);
  followRuntimeRef.current = followRuntime;
  const activeWsRef = useRef<WebSocket | null>(null);

  const loadBothModels = useCallback(async () => {
    const t0 = performance.now();
    setError(null);
    try {
      const [catRes, ovARes, ovBRes] = await Promise.all([
        fetch("/api/v1/architecture/models"),
        fetch("/api/v1/architecture/model_a"),
        fetch("/api/v1/architecture/model_b"),
      ]);
      if (!catRes.ok || !ovARes.ok || !ovBRes.ok) throw new Error("Failed to load extracted architecture.");
      const catJson = (await catRes.json()) as { models: ModelArchitectureOverview[] };
      const ovA = (await ovARes.json()) as ModelArchitectureOverview;
      const ovB = (await ovBRes.json()) as ModelArchitectureOverview;
      setCatalog(catJson.models ?? []);
      setModelsMap({ model_a: ovA, model_b: ovB });
      setArchLoadMs(Number((performance.now() - t0).toFixed(2)));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Architecture request failed.");
    }
  }, []);

  useEffect(() => {
    void loadBothModels();
  }, [loadBothModels]);

  // Real-time WebSocket sync with backend state & transitions (strictly confirmed runtime transitions; StrictMode-safe single socket)
  useEffect(() => {
    let cancelled = false;
    let timer: number | null = null;
    let attempt = 0;
    let hadConnectedOnce = false;

    const connect = async () => {
      if (cancelled) return;
      if (activeWsRef.current && (activeWsRef.current.readyState === WebSocket.OPEN || activeWsRef.current.readyState === WebSocket.CONNECTING)) {
        return;
      }
      setWsState(attempt === 0 ? "connecting" : "reconnecting");
      try {
        const probe = await fetch("/health", { cache: "no-store" });
        if (!probe.ok) throw new Error(`Backend health ${probe.status}`);
      } catch {
        if (cancelled) return;
        setWsState("reconnecting");
        const delay = Math.min(5000, 800 * 2 ** attempt);
        attempt += 1;
        timer = window.setTimeout(() => void connect(), delay);
        return;
      }
      if (cancelled) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${window.location.host}/api/v1/ws/telemetry`);
      activeWsRef.current = ws;

      ws.onopen = () => {
        if (cancelled) {
          ws.close(1000, "unmount");
          return;
        }
        attempt = 0;
        setWsState("connected");
        if (hadConnectedOnce) {
          void loadBothModels();
        }
        hadConnectedOnce = true;
      };
      ws.onmessage = (evt) => {
        if (cancelled) return;
        try {
          const parsed = JSON.parse(String(evt.data)) as TelemetryFrame;
          setFrame(parsed);

          const runtimeTarget = resolveRuntimeActiveModel(parsed);
          if (followRuntimeRef.current) {
            if (runtimeTarget === "model_b") {
              setSelectedModelKey("model_b");
            } else if (runtimeTarget === "model_a") {
              setSelectedModelKey("model_a");
            }
          }

          const evId = parsed.last_execution?.event_id ?? 0;
          if (evId > lastEventIdRef.current) {
            lastEventIdRef.current = evId;
            void loadBothModels();
          }
        } catch {
          // ignore malformed frames cleanly
        }
      };
      ws.onclose = () => {
        if (activeWsRef.current === ws) {
          activeWsRef.current = null;
        }
        if (cancelled) return;
        setWsState("reconnecting");
        const delay = Math.min(6000, 800 * 2 ** attempt);
        attempt += 1;
        timer = window.setTimeout(connect, delay);
      };
      ws.onerror = () => {
        setWsState("reconnecting");
      };
    };

    const closeGracefully = () => {
      const ws = activeWsRef.current;
      activeWsRef.current = null;
      if (!ws) return;
      if (ws.readyState === WebSocket.OPEN) {
        ws.close(1000, "client close");
      } else if (ws.readyState === WebSocket.CONNECTING) {
        ws.addEventListener("open", () => ws.close(1000, "client close"), { once: true });
      }
    };

    const handlePageHide = () => {
      cancelled = true;
      closeGracefully();
    };
    window.addEventListener("pagehide", handlePageHide);
    window.addEventListener("beforeunload", handlePageHide);

    // Short defer avoids StrictMode mount-1 opening & aborting a WS handshake before mount-2 settles
    timer = window.setTimeout(() => void connect(), 60);
    return () => {
      cancelled = true;
      window.removeEventListener("pagehide", handlePageHide);
      window.removeEventListener("beforeunload", handlePageHide);
      if (timer !== null) window.clearTimeout(timer);
      closeGracefully();
    };
  }, [loadBothModels]);

  // FPS measurement loop
  useEffect(() => {
    let frames = 0;
    let last = performance.now();
    let raf = 0;
    const tick = (now: number) => {
      frames += 1;
      if (now - last >= 1000) {
        setFps(Math.round((frames * 1000) / (now - last)));
        frames = 0;
        last = now;
      }
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, []);

  const loadExpandedLayerData = useCallback(
    async (modelKey: "model_a" | "model_b", layerIdx: number, compId: string, offset: number, targetNeuronIdx = 0) => {
      try {
        const [layRes, neuRes, connRes] = await Promise.all([
          fetch(`/api/v1/architecture/${modelKey}/layers/${layerIdx}`),
          fetch(
            `/api/v1/architecture/${modelKey}/layers/${layerIdx}/neurons?component=${encodeURIComponent(compId)}&offset=${offset}&limit=32`
          ),
          fetch(
            `/api/v1/architecture/${modelKey}/layers/${layerIdx}/connections?component=${encodeURIComponent(compId)}&target_neuron=${targetNeuronIdx}&src_offset=0&limit=24&include_weights=true`
          ),
        ]);
        if (layRes.ok) {
          const layJson = (await layRes.json()) as { layer: DecoderLayerSpec };
          setExpandedLayer(layJson.layer);
        }
        if (neuRes.ok) {
          const neuJson = (await neuRes.json()) as { neurons: NeuronItem[] };
          setNeurons(neuJson.neurons ?? []);
          setSelectedNeuron((prev) => prev ?? neuJson.neurons?.[0] ?? null);
        }
        if (connRes.ok) {
          const connJson = (await connRes.json()) as { connections: ConnectionItem[]; weight_status: string };
          setConnections(connJson.connections ?? []);
          setWeightStatus(connJson.weight_status ?? "NOT_REQUESTED");
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to inspect layer details.");
      }
    },
    []
  );

  const handleSelectModelLayer = (modelKey: "model_a" | "model_b", layerIdx: number) => {
    setFollowRuntime(false);
    setSelectedModelKey(modelKey);
    setNeuronOffset(0);
    setSelectedNeuron(null);
    setSelectedConnection(null);
    void loadExpandedLayerData(modelKey, layerIdx, selectedComponentId, 0, 0);
  };

  const handleSelectLayer = (layerIdx: number) => {
    setNeuronOffset(0);
    setSelectedNeuron(null);
    setSelectedConnection(null);
    void loadExpandedLayerData(selectedModelKey, layerIdx, selectedComponentId, 0, 0);
  };

  const handleSelectComponent = (compId: string) => {
    setSelectedComponentId(compId);
    setNeuronOffset(0);
    setSelectedNeuron(null);
    setSelectedConnection(null);
    if (expandedLayer) {
      void loadExpandedLayerData(selectedModelKey, expandedLayer.layer_index, compId, 0, 0);
    }
  };

  const handleSelectNeuron = (n: NeuronItem) => {
    setSelectedNeuron(n);
    setSelectedConnection(null);
    if (expandedLayer) {
      void loadExpandedLayerData(selectedModelKey, expandedLayer.layer_index, n.component_id, neuronOffset, n.neuron_index);
    }
  };

  const runtimeActive = useMemo(() => resolveRuntimeActiveModel(frame), [frame]);
  const overview = selectedModelKey === "model_a" ? modelsMap.model_a : modelsMap.model_b;
  const isSafeState = runtimeActive === "safe_state";
  const isSelectedActive = runtimeActive === selectedModelKey;

  const heapMb = ((performance as unknown as { memory?: { usedJSHeapSize: number } }).memory?.usedJSHeapSize ?? 0) / (1024 * 1024);

  return (
    <div className="viz-shell">
      <header className="viz-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <Layers size={18} color="#38bdf8" />
          <strong style={{ fontSize: 15 }}>Neural Visualizer A — Unified Persistent Architecture</strong>
          <span className={`pill ${wsState === "connected" ? "ok" : "warn"}`}>
            <Radio size={11} /> WS: {wsState}
          </span>
          <span className={`pill ${runtimeActive === "model_a" ? "active" : runtimeActive === "model_b" ? "ok" : isSafeState ? "err" : ""}`}>
            {runtimeActive === "model_a"
              ? "Active: Qwen2.5-3B-Instruct"
              : runtimeActive === "model_b"
                ? "Active: SmolLM2-360M-Instruct"
                : isSafeState
                  ? "SAFE STATE: Model A Restoration Failed"
                  : "Idle (Uninitialized)"}
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <label style={{ display: "inline-flex", alignItems: "center", gap: 5, fontSize: 12, color: "var(--muted)" }}>
            <input
              type="checkbox"
              checked={followRuntime}
              onChange={(e) => setFollowRuntime(e.target.checked)}
            />
            Follow active runtime
          </label>
          <a className="btn" href={`http://${window.location.hostname || "127.0.0.1"}:5173`} target="_blank" rel="noreferrer">
            AI Chat <ExternalLink size={12} />
          </a>
          <a className="btn" href={`http://${window.location.hostname || "127.0.0.1"}:5175`} target="_blank" rel="noreferrer">
            Visualizer B (Full) <ExternalLink size={12} />
          </a>
        </div>
      </header>

      <div className="viz-body">
        <aside className="viz-sidebar">
          <div className="card">
            <h3>Unified Runtime Models</h3>
            {catalog.map((m) => {
              const key: "model_a" | "model_b" = m.role === "model_a" ? "model_a" : "model_b";
              const isRuntimeActive = runtimeActive === key;
              return (
                <div
                  key={m.model_id}
                  className={`card model-card ${isRuntimeActive ? "active-runtime" : "dimmed"}`}
                  style={{ marginTop: 8 }}
                  onClick={() => {
                    setFollowRuntime(false);
                    setExpandedLayer(null);
                    setSelectedModelKey(key);
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                    <strong style={{ fontSize: 12 }}>{m.model_id.split("/")[1] ?? m.model_id}</strong>
                    <span className={`pill ${isRuntimeActive ? "active" : ""}`}>
                      {isRuntimeActive ? "ACTIVE" : runtimeActive === "uninitialized" ? "IDLE" : "DIMMED"}
                    </span>
                  </div>
                  <div className="kv" style={{ marginTop: 6 }}>
                    <span>Layers / Hidden</span>
                    <span className="mono">{m.dimensions.num_hidden_layers}L / {m.dimensions.hidden_size}d</span>
                  </div>
                  <div className="kv">
                    <span>Logical Neurons</span>
                    <span className="mono">{m.totals.total_logical_neurons.toLocaleString()}</span>
                  </div>
                </div>
              );
            })}
          </div>

          {overview ? (
            <div className="card">
              <h3>Inspected Schema ({selectedModelKey === "model_a" ? "Model A" : "Model B"})</h3>
              <div className="kv"><span>Arch</span><strong className="mono">{overview.architecture_type}</strong></div>
              <div className="kv"><span>Unique Params</span><strong className="mono">{overview.totals.unique_parameters.toLocaleString()}</strong></div>
              <div className="kv"><span>Connections</span><strong className="mono">{overview.totals.total_weight_connections.toLocaleString()}</strong></div>
              <div className="kv"><span>GQA Heads</span><strong className="mono">{overview.dimensions.num_attention_heads}Q / {overview.dimensions.num_key_value_heads}KV</strong></div>
              <div className="kv"><span>FFN Dim</span><strong className="mono">{overview.dimensions.intermediate_size}</strong></div>
              <div className="kv"><span>Lifecycle</span><strong className="mono">{frame?.lifecycle_state ?? overview.lifecycle_state}</strong></div>
              <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 6 }}>{overview.totals.tied_weights_note}</div>
            </div>
          ) : null}

          {overview ? (
            <div className="card">
              <h3>All {overview.layers.length} Decoder Layers</h3>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 4 }}>
                {overview.layers.map((l) => (
                  <button
                    key={l.layer_index}
                    type="button"
                    className={`btn ${expandedLayer?.layer_index === l.layer_index ? "primary" : ""}`}
                    style={{ justifyContent: "center", padding: "4px 0", fontSize: 11 }}
                    onClick={() => handleSelectLayer(l.layer_index)}
                  >
                    L{l.layer_index}
                  </button>
                ))}
              </div>
            </div>
          ) : null}
        </aside>

        <main className="viz-canvas-wrap">
          <div style={{ padding: "8px 14px", display: "flex", alignItems: "center", justifyContent: "space-between", borderBottom: "1px solid var(--border)" }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              {expandedLayer ? (
                <>
                  <button type="button" className="btn primary" onClick={() => setExpandedLayer(null)}>
                    <ArrowLeft size={13} /> Complete Architecture
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={expandedLayer.layer_index <= 0}
                    onClick={() => handleSelectLayer(expandedLayer.layer_index - 1)}
                  >
                    <ChevronLeft size={13} /> Prev
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={!overview || expandedLayer.layer_index >= overview.layers.length - 1}
                    onClick={() => handleSelectLayer(expandedLayer.layer_index + 1)}
                  >
                    Next <ChevronRight size={13} />
                  </button>
                  <span className="mono" style={{ fontSize: 12 }}>
                    {selectedModelKey === "model_a" ? "Qwen2.5-3B" : "SmolLM2-360M"} · Layer {expandedLayer.layer_index} • {expandedLayer.neuron_count.toLocaleString()} neurons
                  </span>
                </>
              ) : (
                <span style={{ fontSize: 12.5, color: "var(--muted)" }}>
                  Persistent unified view (Model A 36L + Model B 32L). Active execution illuminates its path cleanly; click any layer or weight line to inspect.
                </span>
              )}
            </div>
            <span className={`pill ${isSelectedActive ? "active" : ""}`}>
              {isSelectedActive ? "Active in Runtime" : runtimeActive === "uninitialized" ? "Standby (Idle)" : "Dimmed (Inactive Path)"}
            </span>
          </div>

          {error ? (
            <div style={{ margin: 14, padding: 10, borderRadius: 8, background: "rgba(251,113,133,0.14)", color: "#fda4af", fontSize: 12 }}>
              {error}
            </div>
          ) : null}

          {modelsMap.model_a && modelsMap.model_b ? (
            <ScalableDiagram
              modelA={modelsMap.model_a}
              modelB={modelsMap.model_b}
              runtimeActive={runtimeActive}
              inspectedModelKey={selectedModelKey}
              expandedLayer={expandedLayer}
              selectedComponentId={selectedComponentId}
              neurons={neurons}
              connections={connections}
              selectedNeuron={selectedNeuron}
              selectedConnection={selectedConnection}
              onSelectModelLayer={handleSelectModelLayer}
              onSelectComponent={handleSelectComponent}
              onSelectNeuron={handleSelectNeuron}
              onSelectConnection={setSelectedConnection}
              onMetrics={setRenderMetrics}
            />
          ) : null}

          <div className="telemetry-strip mono">
            <span>Arch Load: {archLoadMs} ms</span>
            <span>Render: {renderMetrics.renderMs} ms</span>
            <span>Rendered Elements: {renderMetrics.renderedNeurons} neurons / {renderMetrics.renderedConnections} edges</span>
            <span>FPS: {fps}</span>
            <span>JS Heap: {heapMb > 0 ? `${heapMb.toFixed(1)} MiB` : "N/A"}</span>
            <span>Stage: {frame?.execution_stage ?? "idle"}</span>
          </div>
        </main>

        <aside className="viz-inspector">
          <div className="card">
            <h3>Selected Neuron Inspection</h3>
            {selectedNeuron ? (
              <>
                <div className="kv"><span>Neuron ID</span><strong className="mono">{selectedNeuron.neuron_id}</strong></div>
                <div className="kv"><span>Module</span><strong className="mono">{selectedNeuron.module_name}</strong></div>
                <div className="kv"><span>Fan-In Edges</span><strong className="mono">{selectedNeuron.fan_in}</strong></div>
                <div className="kv">
                  <span>Activation</span>
                  <strong className="mono">
                    {selectedNeuron.activation_captured ? selectedNeuron.activation_value : "Not captured (Idle)"}
                  </strong>
                </div>
              </>
            ) : (
              <p style={{ margin: 0, fontSize: 12, color: "var(--muted)" }}>
                Expand a layer and click any neuron circle to inspect real captured runtime telemetry.
              </p>
            )}
          </div>

          {expandedLayer ? (
            <div className="card">
              <h3>Component Neuron Page ({selectedComponentId})</h3>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                <button
                  type="button"
                  className="btn"
                  disabled={neuronOffset <= 0}
                  onClick={() => {
                    const next = Math.max(0, neuronOffset - 32);
                    setNeuronOffset(next);
                    void loadExpandedLayerData(selectedModelKey, expandedLayer.layer_index, selectedComponentId, next, next);
                  }}
                >
                  Prev 32
                </button>
                <span className="mono" style={{ fontSize: 11 }}>offset {neuronOffset}</span>
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    const next = neuronOffset + 32;
                    setNeuronOffset(next);
                    void loadExpandedLayerData(selectedModelKey, expandedLayer.layer_index, selectedComponentId, next, next);
                  }}
                >
                  Next 32
                </button>
              </div>
              <div className="neuron-grid">
                {neurons.map((n) => (
                  <button
                    key={n.neuron_id}
                    type="button"
                    className={`neuron-chip ${selectedNeuron?.neuron_id === n.neuron_id ? "selected" : ""}`}
                    style={{
                      background: !n.activation_captured
                        ? "#1e293b"
                        : (n.activation_value ?? 0) >= 0
                          ? "rgba(56,189,248,0.4)"
                          : "rgba(251,113,133,0.4)",
                    }}
                    onClick={() => handleSelectNeuron(n)}
                    title={n.neuron_id}
                  >
                    {n.neuron_index}
                  </button>
                ))}
              </div>
            </div>
          ) : null}

          <div className="card">
            <h3>Connection &amp; Weight Inspection</h3>
            <div className="kv" style={{ marginBottom: 6 }}>
              <span>Weight Source</span>
              <strong className="mono" style={{ fontSize: 10.5 }}>{weightStatus}</strong>
            </div>
            {selectedConnection ? (
              <div style={{ padding: 8, borderRadius: 8, background: "var(--bg)", marginBottom: 8, fontSize: 11 }} className="mono">
                <div>Type: {selectedConnection.representation_kind ?? "INDIVIDUAL_SCALAR_WEIGHT"}</div>
                {selectedConnection.model_id ? <div>Model: {selectedConnection.model_id.split("/").pop()}</div> : null}
                {selectedConnection.layer_index !== undefined ? <div>Layer: L{selectedConnection.layer_index}</div> : null}
                <div>Src: {selectedConnection.source_neuron_id}</div>
                <div>Dst: {selectedConnection.target_neuron_id}</div>
                <div>Tensor: {selectedConnection.weight_tensor}</div>
                {selectedConnection.weight_shape ? <div>Shape: [{selectedConnection.weight_shape.join(", ")}]</div> : null}
                {selectedConnection.dtype ? <div>Dtype: {selectedConnection.dtype}</div> : null}
                <div>Active Path: {selectedConnection.active_path ? "YES" : "NO (Dimmed)"}</div>
                <div>
                  Weight:{" "}
                  {selectedConnection.weight_available ? selectedConnection.weight_value : "Not loaded / Quantized / Aggregated"}
                </div>
              </div>
            ) : null}
            {connections.slice(0, 12).map((c) => (
              <div
                key={c.connection_id}
                className={`conn-row mono ${selectedConnection?.connection_id === c.connection_id ? "selected" : ""}`}
                onClick={() =>
                  setSelectedConnection({
                    ...c,
                    representation_kind: c.weight_available ? "INDIVIDUAL_SCALAR_WEIGHT" : "ARCHITECTURE_FLOW_EDGE",
                    model_id: overview?.model_id,
                    layer_index: expandedLayer?.layer_index,
                    dtype: overview?.quantization,
                    active_path: isSelectedActive,
                  })
                }
              >
                <span>s{c.source_index} → n{c.target_index}</span>
                <span>{c.weight_available ? c.weight_value : "—"}</span>
              </div>
            ))}
          </div>
        </aside>
      </div>
    </div>
  );
}
