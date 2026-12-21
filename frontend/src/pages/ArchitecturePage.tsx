import { useEffect, useState } from "react";
import { systemApi } from "../services/api";
import type {
  ExecutorDescriptor,
  ExperimentArtifactsResponse,
  PlannedModelRecord,
  SystemStatusResponse,
} from "../types/system";

export function ArchitecturePage() {
  const [models, setModels] = useState<PlannedModelRecord[]>([]);
  const [gemmaSpec, setGemmaSpec] = useState<Record<string, any> | null>(null);
  const [artifacts, setArtifacts] = useState<ExperimentArtifactsResponse | null>(null);
  const [executors, setExecutors] = useState<ExecutorDescriptor[]>([]);
  const [sysStatus, setSysStatus] = useState<SystemStatusResponse | null>(null);

  useEffect(() => {
    void systemApi.getModels().then((res) => {
      setModels(res.models);
      setGemmaSpec(res.gemma3_270m_benchmark_spec);
    });
    void systemApi.getExperimentArtifacts().then(setArtifacts);
    void systemApi.getExecutors().then((res) => setExecutors(res.executors));
    void systemApi.getSystemStatus().then(setSysStatus);
  }, []);

  const p2 = artifacts?.phase2;
  const p3 = artifacts?.phase3;
  const activeModelId = sysStatus?.runtime?.active_model_id ?? null;

  return (
    <section>
      <h1 style={{ margin: 0, fontSize: 22 }}>Model Architecture Explorer</h1>
      <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
        Authoritative live readiness from <span className="mono">/api/v1/executors</span> &amp; <span className="mono">/api/v1/system/status</span>, clearly separated from static SQLite seed metadata.
      </p>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>Live Runtime &amp; Executor Readiness (Authoritative Phase 7.1 State)</h2>
        <div className="kv-row">
          <span>Active GPU Slot / Lifecycle</span>
          <span className="mono">
            {activeModelId ?? "Lazy Unloaded (0 MiB CUDA)"} ({sysStatus?.runtime?.lifecycle_state ?? "normal_model_a"})
          </span>
        </div>
        <table className="data-table" style={{ marginTop: 10 }}>
          <thead>
            <tr>
              <th>Executor ID</th>
              <th>Model Identity</th>
              <th>Live Status</th>
              <th>Precisions</th>
              <th>Artifact / Disclosure</th>
            </tr>
          </thead>
          <tbody>
            {executors.map((ex) => (
              <tr key={ex.executor_id}>
                <td className="mono">{ex.executor_id}</td>
                <td className="mono">{ex.model_identity}</td>
                <td>
                  <span className={`badge ${ex.ready ? "ok" : ex.status === "BLOCKED_OR_UNVALIDATED" ? "err" : "warn"}`}>
                    {ex.status}
                  </span>
                </td>
                <td className="mono">{ex.supported_precisions.join(", ") || "—"}</td>
                <td style={{ fontSize: 12, color: "var(--text-muted)" }}>
                  {ex.artifact_sha256 ? `sha256:${ex.artifact_sha256.slice(0, 12)}… | ` : ""}
                  {ex.research_limitations[0] ?? "—"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>SQLite Static Seed Table (<span className="mono">models_registry</span> — Historical Schema Defaults)</h2>
        <p style={{ margin: "4px 0 8px", fontSize: 12, color: "var(--text-muted)" }}>
          Fresh SQLite databases initialize placeholder Phase 0 rows until updated by baseline verification scripts; consult the Live Runtime table above for real on-disk cache and executor readiness.
        </p>
        <table className="data-table">
          <thead>
            <tr>
              <th>Model ID</th>
              <th>Role</th>
              <th>DB Schema Record</th>
              <th>Precision</th>
              <th>Measured VRAM</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.model_id}>
                <td className="mono">{m.model_id}</td>
                <td>{m.role}</td>
                <td>
                  <span className={`badge ${m.status === "DOWNLOADED_READY" ? "ok" : "warn"}`}>{m.status}</span>
                </td>
                <td className="mono">{m.precision_mode ?? "—"}</td>
                <td className="mono">{m.measured_vram_mib != null ? `${m.measured_vram_mib} MiB` : "Reference only"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="card-grid">
        <div className="card">
          <h2>Model A — Qwen2.5-3B-Instruct (4-bit NF4)</h2>
          <div className="kv-row">
            <span>Layers / Hidden / FFN</span>
            <span className="mono">
              {p3?.qwen_architecture?.num_hidden_layers ?? 36}L / {p3?.qwen_architecture?.hidden_size ?? 2048} /{" "}
              {p3?.qwen_architecture?.intermediate_size ?? 11008}
            </span>
          </div>
          <div className="kv-row">
            <span>Tokenizer BOS / Chat Start</span>
            <span className="mono">
              bos={String(p3?.qwen_architecture?.bos_token ?? null)} (uses &lt;|im_start|&gt;)
            </span>
          </div>
          <div className="kv-row">
            <span>Bias (Attn QKV vs MLP)</span>
            <span className="mono">
              Attn={String(p3?.qwen_architecture?.attn_has_bias ?? true)} | MLP=
              {String(p3?.qwen_architecture?.mlp_has_bias ?? false)}
            </span>
          </div>
          <div className="kv-row">
            <span>Idle / 1024-Ctx Peak VRAM</span>
            <span className="mono">
              {p3?.qwen_nf4_metrics?.idle_allocated_vram_mib ?? "—"} MiB /{" "}
              {p3?.qwen_nf4_metrics?.peak_vram_1024_ctx_mib ?? "—"} MiB
            </span>
          </div>
        </div>

        <div className="card">
          <h2>Model B — SmolLM2-360M-Instruct</h2>
          <div className="kv-row">
            <span>Layers / Hidden / FFN</span>
            <span className="mono">32L / 960 / 2560 (15Q / 5KV GQA)</span>
          </div>
          <div className="kv-row">
            <span>GLU Variant / Biases</span>
            <span className="mono">SwiGLU (silu) | Bias-free</span>
          </div>
          <div className="kv-row">
            <span>BF16 / FP32 VRAM</span>
            <span className="mono">
              {p2?.precision_runs?.bf16?.allocated_vram_mib ?? "—"} MiB /{" "}
              {p2?.precision_runs?.fp32?.allocated_vram_mib ?? "—"} MiB
            </span>
          </div>
          <div className="kv-row">
            <span>Isolated GLU Compatibility Max Diff</span>
            <span className="mono">{p2?.glu_unit_compatibility?.smollm2_swiglu_formula_max_diff ?? "—"}</span>
          </div>
        </div>

        <div className="card">
          <h2>Gemma 3 270M — Research Benchmark Reference</h2>
          <div className="kv-row">
            <span>Weights Status</span>
            <span className="badge warn">{String(gemmaSpec?.weights_status ?? "GATED_STRUCTURAL_REFERENCE")}</span>
          </div>
          <div className="kv-row">
            <span>Layers / Hidden / FFN</span>
            <span className="mono">
              {gemmaSpec?.num_hidden_layers ?? 18}L / {gemmaSpec?.hidden_size ?? 640} /{" "}
              {gemmaSpec?.intermediate_size ?? 2048} (head_dim {gemmaSpec?.head_dim ?? 256})
            </span>
          </div>
          <div className="kv-row">
            <span>GLU &amp; Norm Structure</span>
            <span className="mono">
              {gemmaSpec?.glu_variant ?? "GeGLU"} | {gemmaSpec?.norms_per_decoder_layer ?? 4}x RMSNorm (1+w)
            </span>
          </div>
          <div className="kv-row">
            <span>Attention</span>
            <span className="mono">4Q / 1KV + QK-norm + window {gemmaSpec?.sliding_window ?? 512}</span>
          </div>
        </div>
      </div>
    </section>
  );
}
