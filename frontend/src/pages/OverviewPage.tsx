import { useCallback, useEffect, useState } from "react";
import { ApiClientError, systemApi } from "../services/api";
import type { HealthResponse, SystemStatusResponse } from "../types/system";

export function OverviewPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [status, setStatus] = useState<SystemStatusResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadTelemetry = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [h, s] = await Promise.all([
        systemApi.getHealth(),
        systemApi.getSystemStatus(),
      ]);
      setHealth(h);
      setStatus(s);
    } catch (err) {
      const msg =
        err instanceof ApiClientError
          ? `${err.message} (status ${err.status})`
          : "Unable to connect to backend";
      setError(msg);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadTelemetry();
  }, [loadTelemetry]);

  return (
    <section>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>AI Inside AI — Research Workbench Overview</h1>
          <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
            Local telemetry for RTX 4050 VRAM bounds, Argon2id/DPAPI security policy, and registered dual-LLM roster.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void loadTelemetry()} disabled={loading}>
          {loading ? "Checking..." : "Refresh Status"}
        </button>
      </div>

      {loading && (
        <div className="card" style={{ marginTop: 16 }}>
          <span className="badge warn">Loading backend telemetry...</span>
        </div>
      )}

      {error && (
        <div className="card" style={{ marginTop: 16, borderColor: "rgba(251,113,133,0.45)" }}>
          <span className="badge err">Backend Unreachable</span>
          <p style={{ margin: "10px 0 0", fontSize: 13 }} className="mono">
            {error}
          </p>
        </div>
      )}

      {!loading && !error && health && status && (
        <div className="card-grid">
          <div className="card">
            <h2>Backend & Database</h2>
            <div className="kv-row">
              <span>API Health</span>
              <span className="badge ok">{health.status.toUpperCase()}</span>
            </div>
            <div className="kv-row">
              <span>SQLite Status</span>
              <span className="badge ok">{health.database_ok ? "CONNECTED" : "ERROR"}</span>
            </div>
            <div className="kv-row">
              <span>Phase</span>
              <span className="mono">{status.phase}</span>
            </div>
          </div>

          <div className="card">
            <h2>CUDA & GPU Environment</h2>
            <div className="kv-row">
              <span>Python</span>
              <span className="mono">{status.hardware.python_version}</span>
            </div>
            <div className="kv-row">
              <span>PyTorch</span>
              <span className="mono">{status.hardware.torch_version}</span>
            </div>
            <div className="kv-row">
              <span>CUDA Available</span>
              <span className={`badge ${status.hardware.cuda_available ? "ok" : "err"}`}>
                {String(status.hardware.cuda_available)}
              </span>
            </div>
            <div className="kv-row">
              <span>GPU</span>
              <span className="mono">{status.hardware.gpu?.name ?? "None detected"}</span>
            </div>
            <div className="kv-row">
              <span>VRAM (Allocated / Free / Total)</span>
              <span className="mono">
                {status.hardware.gpu
                  ? `${status.hardware.gpu.torch_allocated_mib} / ${status.hardware.gpu.free_vram_mib} / ${status.hardware.gpu.total_vram_mib} MiB`
                  : "—"}
              </span>
            </div>
            <div className="kv-row">
              <span>System RAM (Avail / Total | Process)</span>
              <span className="mono">
                {status.hardware.ram
                  ? `${status.hardware.ram.available_ram_mib} / ${status.hardware.ram.total_ram_mib} MiB | RSS ${status.hardware.ram.process_rss_mib} MiB`
                  : "—"}
              </span>
            </div>
          </div>

          <div className="card">
            <h2>Live Runtime &amp; Executor Readiness</h2>
            <div className="kv-row">
              <span>Lifecycle State</span>
              <span className="badge ok">{status.runtime?.lifecycle_state ?? "normal_model_a"}</span>
            </div>
            <div className="kv-row">
              <span>Active Resident Model</span>
              <span className="mono">{status.runtime?.active_model_id ?? "Lazy / Idle (0 VRAM)"}</span>
            </div>
            <div className="kv-row">
              <span>Ready Executors</span>
              <span className="mono">{status.runtime?.ready_executors?.join(", ") || "—"}</span>
            </div>
          </div>

          <div className="card">
            <h2>Security Contracts</h2>
            <div className="kv-row">
              <span>DPAPI Supported</span>
              <span className={`badge ${status.security.dpapi_supported ? "ok" : "warn"}`}>
                {String(status.security.dpapi_supported)}
              </span>
            </div>
            <div className="kv-row">
              <span>Trigger Min-Entropy (λ)</span>
              <span className="mono">{status.security.trigger_min_entropy_bits} bits</span>
            </div>
            <div className="kv-row">
              <span>Failure Tag Length (r)</span>
              <span className="mono">{status.security.locker_failure_tag_bits} bits</span>
            </div>
            <div className="kv-row">
              <span>Argon2id Memory</span>
              <span className="mono">{status.security.argon2_memory_cost_kib} KiB</span>
            </div>
          </div>

          <div className="card">
            <h2>Model Roster &amp; Residency</h2>
            {status.planned_models.map((m) => {
              const isResident = status.runtime?.active_model_id === m.model_id;
              return (
                <div className="kv-row" key={m.model_id}>
                  <span className="mono">{m.model_id}</span>
                  <span className={`badge ${isResident ? "ok" : "warn"}`}>
                    {m.role} | {isResident ? "RESIDENT" : "ON DISK"}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
