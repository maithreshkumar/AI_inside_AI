import React, { useCallback, useEffect, useMemo, useState } from "react";
import { detectBrowserGPUCapabilities } from "./gpuCapabilities";
import { WebGLFullDetailRenderer, type NeuronPickResult } from "./components/WebGLFullDetailRenderer";
import type {
  FullRenderStats,
  GPUCapabilityReport,
  ModelArchitectureOverview,
  RuntimeActiveTarget,
  TelemetryFrame,
} from "./types";

const API_BASE = "";

interface InspectedWeightData {
  weight_status: string;
  quantization?: string;
  connections: Array<{
    source_index: number;
    target_index: number;
    weight_value: number | null;
    weight_tensor?: string;
  }>;
}

function getJsHeapMb(): number | null {
  const perf = performance as unknown as { memory?: { usedJSHeapSize: number } };
  if (perf.memory && typeof perf.memory.usedJSHeapSize === "number") {
    return Number((perf.memory.usedJSHeapSize / (1024 * 1024)).toFixed(1));
  }
  return null;
}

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

export function App(): React.ReactElement {
  const [capabilities, setCapabilities] = useState<GPUCapabilityReport | null>(null);
  const [modelsSummary, setModelsSummary] = useState<Record<string, ModelArchitectureOverview>>({});
  const [modelAOverview, setModelAOverview] = useState<ModelArchitectureOverview | null>(null);
  const [modelBOverview, setModelBOverview] = useState<ModelArchitectureOverview | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryFrame | null>(null);
  const [wsConnected, setWsConnected] = useState(false);

  const [maxNeuronBudget, setMaxNeuronBudget] = useState<number>(1_600_000);
  const [maxEdgeBudget, setMaxEdgeBudget] = useState<number>(60_000);
  const [cancelToken, setCancelToken] = useState<number>(0);
  const [rebuildToken, setRebuildToken] = useState<number>(0);

  const [stats, setStats] = useState<FullRenderStats>({
    status: "IDLE",
    progressPct: 0,
    neuronsRepresented: 0,
    connectionsRepresented: 0,
    neuronsRendered: 0,
    connectionsRendered: 0,
    neuronsDeferred: 0,
    connectionsDeferred: 0,
    gpuBufferBytes: 0,
    initialRenderMs: 0,
    fps: 0,
    statusDetail: "Probing GPU capabilities...",
  });

  const [pickedNeuron, setPickedNeuron] = useState<NeuronPickResult | null>(null);
  const [inspectedWeights, setInspectedWeights] = useState<InspectedWeightData | null>(null);
  const [jsHeapMb, setJsHeapMb] = useState<number | null>(getJsHeapMb());

  useEffect(() => {
    detectBrowserGPUCapabilities().then((caps) => {
      setCapabilities(caps);
      setMaxNeuronBudget(caps.recommendedMaxNeuronInstances);
      setMaxEdgeBudget(Math.min(caps.recommendedMaxEdgeCount, 60_000));
    });
  }, []);

  const loadUnifiedModels = useCallback(async () => {
    const [listRes, resA, resB] = await Promise.all([
      fetch(`${API_BASE}/api/v1/architecture/models`),
      fetch(`${API_BASE}/api/v1/architecture/model_a`),
      fetch(`${API_BASE}/api/v1/architecture/model_b`),
    ]);
    if (listRes.ok) {
      const data = await listRes.json();
      const rawModels = data.models;
      if (Array.isArray(rawModels)) {
        const mapped: Record<string, ModelArchitectureOverview> = {};
        for (const item of rawModels as ModelArchitectureOverview[]) {
          if (item && item.role) mapped[item.role] = item;
        }
        setModelsSummary(mapped);
      } else {
        setModelsSummary(rawModels || {});
      }
    }
    if (resA.ok) setModelAOverview(await resA.json());
    if (resB.ok) setModelBOverview(await resB.json());
  }, []);

  useEffect(() => {
    void loadUnifiedModels();
  }, [loadUnifiedModels]);

  useEffect(() => {
    let cancelled = false;
    let activeWs: WebSocket | null = null;
    let retryTimer: number | null = null;
    let attempt = 0;
    let hadConnectedOnce = false;
    let lastEventSeen = -1;

    const connect = async () => {
      if (cancelled) return;
      if (activeWs && (activeWs.readyState === WebSocket.OPEN || activeWs.readyState === WebSocket.CONNECTING)) {
        return;
      }
      try {
        const probe = await fetch("/health", { cache: "no-store" });
        if (!probe.ok) throw new Error(`Backend health ${probe.status}`);
      } catch {
        if (cancelled) return;
        setWsConnected(false);
        retryTimer = window.setTimeout(() => void connect(), Math.min(5000, 800 * 2 ** attempt));
        attempt += 1;
        return;
      }
      if (cancelled) return;
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${window.location.host}/api/v1/ws/telemetry`);
      activeWs = ws;

      ws.onopen = () => {
        if (cancelled) {
          ws.close(1000, "unmount");
          return;
        }
        attempt = 0;
        setWsConnected(true);
        if (hadConnectedOnce) {
          void loadUnifiedModels();
        }
        hadConnectedOnce = true;
      };
      ws.onclose = () => {
        if (activeWs === ws) {
          activeWs = null;
        }
        if (cancelled) return;
        setWsConnected(false);
        retryTimer = window.setTimeout(connect, Math.min(5000, 750 * 2 ** attempt));
        attempt += 1;
      };
      ws.onerror = () => {
        setWsConnected(false);
      };
      ws.onmessage = (ev) => {
        if (cancelled) return;
        try {
          const frame: TelemetryFrame = JSON.parse(ev.data);
          setTelemetry(frame);
          setJsHeapMb(getJsHeapMb());
          const evId = frame.last_execution?.event_id ?? 0;
          if (evId > lastEventSeen) {
            lastEventSeen = evId;
            if (hadConnectedOnce && evId > 0) {
              void loadUnifiedModels();
            }
          }
        } catch {
          // Ignore malformed frame
        }
      };
    };

    const closeGracefully = () => {
      const ws = activeWs;
      activeWs = null;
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

    retryTimer = window.setTimeout(() => void connect(), 60);
    return () => {
      cancelled = true;
      window.removeEventListener("pagehide", handlePageHide);
      window.removeEventListener("beforeunload", handlePageHide);
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      closeGracefully();
    };
  }, [loadUnifiedModels]);

  const handleNeuronPick = async (pick: NeuronPickResult) => {
    setPickedNeuron(pick);
    const maxLayers = pick.modelKey === "model_a" ? 36 : 32;
    if (pick.layerIndex < 0 || pick.layerIndex >= maxLayers) {
      setInspectedWeights({
        weight_status: "ENDPOINT_OR_HEAD_SUMMARY",
        quantization: pick.dtype,
        connections: [],
      });
      return;
    }
    try {
      const res = await fetch(
        `${API_BASE}/api/v1/architecture/${pick.modelKey}/layers/${pick.layerIndex}/connections?component=${encodeURIComponent(
          pick.componentId
        )}&target_neuron=${pick.neuronIndex}&src_offset=0&limit=8&include_weights=true`
      );
      if (res.ok) {
        const data = await res.json();
        setInspectedWeights(data);
      }
    } catch {
      setInspectedWeights(null);
    }
  };

  const runtimeActive = useMemo(() => resolveRuntimeActiveModel(telemetry), [telemetry]);
  const activeModelId =
    runtimeActive === "model_a"
      ? "Qwen/Qwen2.5-3B-Instruct"
      : runtimeActive === "model_b"
        ? "HuggingFaceTB/SmolLM2-360M-Instruct"
        : runtimeActive === "safe_state"
          ? "Safe State (Model A Error)"
          : "Uninitialized";

  const statusPillClass =
    stats.status === "FULL_NEURONS_BOUNDED_EDGES" || stats.status === "RECOVERED"
      ? "pill ok"
      : stats.status === "PARTIAL_OVERFLOW" || stats.status === "INITIALIZING"
        ? "pill warn"
        : stats.status === "CANCELLED" || stats.status === "CONTEXT_LOST"
          ? "pill err"
          : "pill";

  return (
    <div className="full-shell">
      <header className="full-header">
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <strong style={{ fontSize: 15 }}>Neural Visualizer B — Unified Full-Detail WebGL2</strong>
          <span className={statusPillClass} data-testid="full-render-status">
            {stats.status}
          </span>
          <span className={wsConnected ? "pill ok" : "pill warn"}>
            {wsConnected ? "Telemetry Live" : "Telemetry Reconnecting"}
          </span>
          <span
            className={`pill ${runtimeActive === "model_a" ? "active" : runtimeActive === "model_b" ? "ok" : runtimeActive === "safe_state" ? "err" : ""}`}
            data-testid="full-active-target"
          >
            {runtimeActive === "model_a"
              ? "Active: Qwen2.5-3B"
              : runtimeActive === "model_b"
                ? "Active: SmolLM2-360M"
                : runtimeActive === "safe_state"
                  ? "SAFE STATE"
                  : "Standby (Idle)"}
          </span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <button
            type="button"
            className="btn"
            data-testid="cancel-render-btn"
            onClick={() => setCancelToken((t) => t + 1)}
          >
            Cancel Render
          </button>
          <button
            type="button"
            className="btn primary"
            data-testid="rebuild-render-btn"
            onClick={() => setRebuildToken((t) => t + 1)}
          >
            Re-render Full Scene
          </button>
          <a className="btn" href={`http://${window.location.hostname || "127.0.0.1"}:5173`} target="_blank" rel="noreferrer">
            Chat App (:5173)
          </a>
          <a className="btn" href={`http://${window.location.hostname || "127.0.0.1"}:5174`} target="_blank" rel="noreferrer">
            Visualizer A (:5174)
          </a>
        </div>
      </header>

      <div className="full-body">
        <aside className="full-sidebar">
          <div className="card">
            <h3>Active Runtime Target</h3>
            <div className="kv">
              <span>Backend Active Model</span>
              <strong className="mono">{activeModelId.split("/").pop()}</strong>
            </div>
            <div className="kv">
              <span>Execution Stage</span>
              <strong className="mono">{telemetry?.execution_stage ?? "idle"}</strong>
            </div>
          </div>

          {(["model_a", "model_b"] as const).map((key) => {
            const m = modelsSummary[key];
            if (!m) return null;
            const isActiveRuntime = runtimeActive === key;
            return (
              <div
                key={key}
                className={`card model-card ${isActiveRuntime ? "active-runtime" : runtimeActive === "uninitialized" ? "" : "dimmed"}`}
                data-testid={`full-model-card-${key}`}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{m.model_id.split("/").pop()}</strong>
                  <span className={isActiveRuntime ? "pill active" : "pill"}>
                    {isActiveRuntime ? "ACTIVE" : runtimeActive === "uninitialized" ? "IDLE" : "DIMMED"}
                  </span>
                </div>
                <div className="kv">
                  <span>Logical Neurons</span>
                  <strong className="mono">{m.totals.total_logical_neurons.toLocaleString()}</strong>
                </div>
                <div className="kv">
                  <span>Unique Params</span>
                  <strong className="mono">{(m.totals.unique_parameters / 1e6).toFixed(2)}M</strong>
                </div>
                <div className="kv">
                  <span>Layers / Hidden</span>
                  <strong className="mono">
                    {m.dimensions.num_hidden_layers}L / {m.dimensions.hidden_size}d
                  </strong>
                </div>
              </div>
            );
          })}

          <div className="card">
            <h3>Hardware &amp; GPU Budgets</h3>
            {capabilities ? (
              <>
                <div className="kv">
                  <span>Render Backend</span>
                  <strong className="mono">{capabilities.backend}</strong>
                </div>
                <div className="kv">
                  <span>GPU Renderer</span>
                  <strong className="mono" style={{ maxWidth: 165, overflow: "hidden", textOverflow: "ellipsis" }}>
                    {capabilities.renderer}
                  </strong>
                </div>
                <div className="kv">
                  <span>WebGPU Available</span>
                  <strong className="mono">{String(capabilities.webgpuAvailable)}</strong>
                </div>
                <div style={{ marginTop: 8 }}>
                  <label style={{ fontSize: 11, color: "var(--muted)", display: "block" }}>
                    Neuron Budget Cap: <strong className="mono">{maxNeuronBudget.toLocaleString()}</strong>
                  </label>
                  <input
                    type="range"
                    min={100_000}
                    max={capabilities.recommendedMaxNeuronInstances}
                    step={50_000}
                    value={maxNeuronBudget}
                    onChange={(e) => setMaxNeuronBudget(Number(e.target.value))}
                    style={{ width: "100%" }}
                  />
                </div>
                <div style={{ marginTop: 6 }}>
                  <label style={{ fontSize: 11, color: "var(--muted)", display: "block" }}>
                    Dense Edge Budget: <strong className="mono">{maxEdgeBudget.toLocaleString()}</strong>
                  </label>
                  <input
                    type="range"
                    min={0}
                    max={capabilities.recommendedMaxEdgeCount}
                    step={20_000}
                    value={maxEdgeBudget}
                    onChange={(e) => setMaxEdgeBudget(Number(e.target.value))}
                    style={{ width: "100%" }}
                  />
                </div>
              </>
            ) : (
              <div style={{ fontSize: 12, color: "var(--muted)" }}>Detecting browser WebGL2/WebGPU...</div>
            )}
          </div>
        </aside>

        <main className="full-stage">
          {modelAOverview && modelBOverview && capabilities ? (
            <WebGLFullDetailRenderer
              modelA={modelAOverview}
              modelB={modelBOverview}
              capabilities={capabilities}
              runtimeActive={runtimeActive}
              maxNeuronBudget={maxNeuronBudget}
              maxEdgeBudget={maxEdgeBudget}
              cancelToken={cancelToken}
              rebuildToken={rebuildToken}
              onStatsUpdate={setStats}
              onNeuronSelect={handleNeuronPick}
            />
          ) : (
            <div style={{ padding: 24, color: "var(--muted)" }}>Loading unified model architecture metadata...</div>
          )}

          <div className="telemetry-strip">
            <span>
              Lifecycle: <strong className="mono">{telemetry?.lifecycle_state ?? "IDLE"}</strong>
            </span>
            <span>
              VRAM:{" "}
              <strong className="mono">
                {telemetry?.swap_status?.allocated_vram_mib?.toFixed(1) ?? "0.0"} /{" "}
                {telemetry?.gpu?.total_vram_mib?.toFixed(0) ?? "6144"} MiB
              </strong>
            </span>
            <span>
              JS Heap: <strong className="mono">{jsHeapMb !== null ? `${jsHeapMb} MB` : "N/A"}</strong>
            </span>
            <span>
              FPS: <strong className="mono" data-testid="full-fps">{stats.fps}</strong>
            </span>
            <span>
              Upload Time: <strong className="mono">{stats.initialRenderMs} ms</strong>
            </span>
          </div>
        </main>

        <aside className="full-inspector">
          <div className="card">
            <h3>Unified Representation Accounting</h3>
            <div style={{ fontSize: 11.5, color: "var(--muted)", marginBottom: 4 }}>{stats.statusDetail}</div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${stats.progressPct}%` }} />
            </div>
            <div className="kv" style={{ marginTop: 8 }}>
              <span>Upload Progress</span>
              <strong className="mono">{stats.progressPct}%</strong>
            </div>
            <div className="kv">
              <span>Duplicate Networks</span>
              <strong className="mono">0 (Single Canvas)</strong>
            </div>
            <div className="kv">
              <span>Unified Visual Sites</span>
              <strong className="mono" data-testid="neurons-represented">
                {stats.neuronsRepresented.toLocaleString()}
              </strong>
            </div>
            <div className="kv">
              <span>Model A / Model B Logical</span>
              <strong className="mono">
                {modelAOverview?.totals.total_logical_neurons.toLocaleString() ?? "—"} /{" "}
                {modelBOverview?.totals.total_logical_neurons.toLocaleString() ?? "—"}
              </strong>
            </div>
            <div className="kv">
              <span>Sites Rendered (Live GPU)</span>
              <strong className="mono" data-testid="neurons-rendered">
                {stats.neuronsRendered.toLocaleString()}
              </strong>
            </div>
            <div className="kv">
              <span>Sites Deferred</span>
              <strong className="mono" data-testid="neurons-deferred">
                {stats.neuronsDeferred.toLocaleString()}
              </strong>
            </div>
            <div className="kv">
              <span>Connections Rendered</span>
              <strong className="mono" data-testid="connections-rendered">
                {stats.connectionsRendered.toLocaleString()}
              </strong>
            </div>
            <div className="kv">
              <span>Connections Deferred</span>
              <strong className="mono">{stats.connectionsDeferred.toLocaleString()}</strong>
            </div>
            <div className="kv">
              <span>GPU Vertex Buffer</span>
              <strong className="mono">{(stats.gpuBufferBytes / (1024 * 1024)).toFixed(2)} MiB</strong>
            </div>
          </div>

          <div className="card">
            <h3>Spatial Neuron &amp; Weight Inspector</h3>
            {pickedNeuron ? (
              <>
                <div className="kv">
                  <span>Model</span>
                  <strong className="mono">{pickedNeuron.modelId.split("/").pop()}</strong>
                </div>
                <div className="kv">
                  <span>Layer</span>
                  <strong className="mono">Layer {pickedNeuron.layerIndex}</strong>
                </div>
                <div className="kv">
                  <span>Component</span>
                  <strong className="mono">{pickedNeuron.componentId}</strong>
                </div>
                <div className="kv">
                  <span>Tensor</span>
                  <strong className="mono" style={{ fontSize: 10 }}>{pickedNeuron.weightTensor}</strong>
                </div>
                <div className="kv">
                  <span>Shape / Dtype</span>
                  <strong className="mono">[{pickedNeuron.weightShape.join(", ")}] · {pickedNeuron.dtype}</strong>
                </div>
                <div className="kv">
                  <span>Active Execution Path</span>
                  <strong className="mono">{runtimeActive === pickedNeuron.modelKey ? "YES (Active)" : "NO (Dimmed)"}</strong>
                </div>
                <div className="kv">
                  <span>Neuron Index</span>
                  <strong className="mono">
                    #{pickedNeuron.neuronIndex.toLocaleString()} / {pickedNeuron.totalInComponent.toLocaleString()}
                  </strong>
                </div>
                {inspectedWeights && (
                  <div style={{ marginTop: 8 }}>
                    <div style={{ fontSize: 11, color: "var(--muted)", marginBottom: 4 }}>
                      Weight Read Status: <strong className="mono">{inspectedWeights.weight_status}</strong>
                    </div>
                    {inspectedWeights.connections.map((c) => (
                      <div key={`${c.source_index}-${c.target_index}`} className="kv mono" style={{ fontSize: 11 }}>
                        <span>in[{c.source_index}] →</span>
                        <strong>
                          {c.weight_value !== null && c.weight_value !== undefined
                            ? c.weight_value.toFixed(5)
                            : "not resident / packed"}
                        </strong>
                      </div>
                    ))}
                  </div>
                )}
              </>
            ) : (
              <div style={{ fontSize: 12, color: "var(--muted)" }}>
                Click any neuron cluster on the single continuous WebGL2 canvas to inspect its active/inactive model tensor, layer, component, and backend weights.
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}

export default App;
