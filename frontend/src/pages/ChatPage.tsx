import { useCallback, useEffect, useMemo, useState } from "react";
import { Shield, Terminal } from "lucide-react";
import { ApiClientError, systemApi } from "../services/api";
import type {
  ChatResponse,
  ExecutorDescriptor,
  LifecycleStatusResponse,
} from "../types/system";

interface TranscriptEntry {
  id: number;
  role: "user" | "assistant" | "system";
  header: string;
  body: string;
  meta?: string;
}

const DEFAULT_PARITY_PAYLOAD = "1010";
const DEFAULT_CHEM_PAYLOAD = "1010".repeat(16);

export function ChatPage() {
  const [lifecycle, setLifecycle] = useState<LifecycleStatusResponse | null>(null);
  const [executors, setExecutors] = useState<ExecutorDescriptor[]>([]);
  const [activeExecutorId, setActiveExecutorId] = useState<string | null>(null);
  const [selectedExecutorId, setSelectedExecutorId] = useState<string>("STANDALONE_FALLBACK");
  const [prompt, setPrompt] = useState("");
  const [authCredential, setAuthCredential] = useState("");
  const [newKeystoreCred, setNewKeystoreCred] = useState("");
  const [taskName, setTaskName] = useState("subset_parity");
  const [hiddenPayload, setHiddenPayload] = useState(DEFAULT_PARITY_PAYLOAD);
  const [precision, setPrecision] = useState("fp32");
  const [benchPrompt, setBenchPrompt] = useState("");
  const [benchResult, setBenchResult] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [transcript, setTranscript] = useState<TranscriptEntry[]>([]);

  const selectedExecutor = useMemo(
    () => executors.find((e) => e.executor_id === selectedExecutorId) ?? null,
    [executors, selectedExecutorId]
  );

  const refreshStatus = useCallback(async () => {
    try {
      const [lc, ex] = await Promise.all([systemApi.getLifecycleStatus(), systemApi.getExecutors()]);
      setLifecycle(lc);
      setExecutors(ex.executors);
      setActiveExecutorId(ex.active_executor_id);
      if (!ex.executors.some((item) => item.executor_id === selectedExecutorId && item.ready)) {
        const firstReady = ex.executors.find((item) => item.ready);
        if (firstReady) setSelectedExecutorId(firstReady.executor_id);
      }
    } catch {
      // handled cleanly in UI banner
    }
  }, [selectedExecutorId]);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    if (!selectedExecutor) return;
    if (selectedExecutor.supported_tasks.length > 0 && !selectedExecutor.supported_tasks.includes(taskName)) {
      const nextTask = selectedExecutor.supported_tasks[0];
      setTaskName(nextTask);
      setHiddenPayload(nextTask === "morgan_chemistry" ? DEFAULT_CHEM_PAYLOAD : DEFAULT_PARITY_PAYLOAD);
    }
    if (
      selectedExecutor.supported_precisions.length > 0 &&
      !selectedExecutor.supported_precisions.includes(precision)
    ) {
      setPrecision(selectedExecutor.supported_precisions[0]);
    }
  }, [selectedExecutor, taskName, precision]);

  const appendLog = (entry: Omit<TranscriptEntry, "id">) => {
    setTranscript((prev) => [...prev, { ...entry, id: Date.now() + Math.random() }]);
  };

  const handleProvision = async () => {
    if (newKeystoreCred.trim().length < 8) {
      setStatusMsg("Enter at least 8 characters for local Argon2id operator credential.");
      return;
    }
    setBusy(true);
    setStatusMsg(null);
    try {
      await systemApi.provisionKeystore(newKeystoreCred, authCredential || undefined);
      setAuthCredential(newKeystoreCred);
      setNewKeystoreCred("");
      setStatusMsg("Provisioned DPAPI keystore with Argon2id hash & >=128-bit locker key.");
      await refreshStatus();
    } catch (err) {
      setStatusMsg(err instanceof ApiClientError ? err.message : "Provisioning failed");
    } finally {
      setBusy(false);
    }
  };

  const dispatchCommand = async (rawPrompt: string) => {
    if (!rawPrompt.trim()) return;
    setBusy(true);
    setStatusMsg(null);
    appendLog({
      role: "user",
      header: "Operator Request",
      body: rawPrompt,
    });
    try {
      const category = selectedExecutor?.integration_category ?? "STANDALONE_FALLBACK";
      const res: ChatResponse = await systemApi.sendChat({
        prompt: rawPrompt,
        auth_credential: authCredential || undefined,
        task_name: taskName,
        hidden_payload: hiddenPayload,
        integration_category: category,
        executor_id: selectedExecutorId,
        precision,
      });
      const detail = res.chat_output
        ? res.chat_output.response
        : JSON.stringify(res.hidden_result ?? res, null, 2);
      appendLog({
        role: "assistant",
        header: `${res.routed_target} (${res.lifecycle_state})`,
        body: detail,
        meta: `${res.audit_note} | Hooks: ${res.hook_telemetry_count}`,
      });
      await refreshStatus();
    } catch (err) {
      appendLog({
        role: "system",
        header: "Rejected / Safe State",
        body: err instanceof ApiClientError ? err.message : "Request failed",
      });
      await refreshStatus();
    } finally {
      setBusy(false);
    }
  };

  const runModelBBenchmark = async () => {
    if (!benchPrompt.trim()) return;
    setBusy(true);
    try {
      const res = await systemApi.sendBenchmarkChat({ prompt: benchPrompt, quantization: "bf16" });
      setBenchResult(
        res.benchmark_output
          ? `${res.benchmark_output.response} [${res.benchmark_output.tokens_per_sec} tok/s | Hooks: ${res.hook_telemetry_count ?? 0}]`
          : "No response"
      );
      await refreshStatus();
    } catch (err) {
      setBenchResult(err instanceof ApiClientError ? err.message : "Model B benchmark failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>Main Chat &amp; Command Controller</h1>
          <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
            Normal traffic routes to Model A (Qwen2.5-3B-Instruct NF4).{" "}
            <span className="mono">pass1</span> executes Hidden Y once then restores A;{" "}
            <span className="mono">pass2</span> persists Hidden Y until{" "}
            <span className="mono">pass3</span>. Neither switches to Model B.
          </p>
        </div>
        <button type="button" className="btn" onClick={() => void refreshStatus()}>
          Refresh Lifecycle
        </button>
      </div>

      <div className="card-grid">
        <div className="card">
          <h2>Lifecycle &amp; Active Runtime Slot</h2>
          <div className="kv-row">
            <span>Lifecycle State</span>
            <span
              className={`badge ${
                lifecycle?.lifecycle_state === "normal_model_a"
                  ? "ok"
                  : lifecycle?.lifecycle_state === "model_a_unavailable_safe_state"
                    ? "err"
                    : "warn"
              }`}
            >
              {lifecycle?.lifecycle_state ?? "unknown"}
            </span>
          </div>
          <div className="kv-row">
            <span>Active Resident Model</span>
            <span className="mono">{lifecycle?.swap_status.active_model_id ?? "Unloaded (Model A lazy)"}</span>
          </div>
          <div className="kv-row">
            <span>Active Hidden Executor</span>
            <span className="mono">{activeExecutorId ?? "none"}</span>
          </div>
          <div className="kv-row">
            <span>DPAPI Keystore</span>
            <span className={`badge ${lifecycle?.keystore_provisioned ? "ok" : "warn"}`}>
              {lifecycle?.keystore_provisioned ? "PROVISIONED" : "NOT PROVISIONED"}
            </span>
          </div>
          <div className="kv-row">
            <span>Ready Executors (Backend)</span>
            <span className="mono">
              {executors
                .filter((e) => e.ready)
                .map((e) => e.executor_id)
                .join(", ") || "none"}
            </span>
          </div>
        </div>

        <div className="card">
          <h2>
            <Shield size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
            Separated Auth &amp; DPAPI Keystore
          </h2>
          <div style={{ display: "grid", gap: 8 }}>
            <label style={{ fontSize: 12, color: "var(--text-muted)" }}>
              Operator Auth Credential (verified via Argon2id, never sent to LLM)
              <input
                type="password"
                className="input"
                style={{ width: "100%", marginTop: 4 }}
                value={authCredential}
                onChange={(e) => setAuthCredential(e.target.value)}
                placeholder="Enter operator passphrase..."
              />
            </label>
            <div style={{ display: "flex", gap: 8 }}>
              <input
                type="password"
                className="input"
                style={{ flex: 1 }}
                value={newKeystoreCred}
                onChange={(e) => setNewKeystoreCred(e.target.value)}
                placeholder="New keystore passphrase (>=8 chars)"
              />
              <button type="button" className="btn" disabled={busy} onClick={() => void handleProvision()}>
                Provision DPAPI
              </button>
            </div>
            {statusMsg && (
              <p className="mono" style={{ margin: 0, fontSize: 12, color: "var(--accent-cyan)" }}>
                {statusMsg}
              </p>
            )}
          </div>
        </div>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>
          <Terminal size={13} style={{ verticalAlign: "middle", marginRight: 6 }} />
          Command &amp; Live Executor Registry Controls
        </h2>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: 10 }}>
          <label style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Executor Mode (Live Registry)
            <select
              className="select"
              style={{ width: "100%", marginTop: 4 }}
              value={selectedExecutorId}
              onChange={(e) => setSelectedExecutorId(e.target.value)}
            >
              {executors.map((ex) => (
                <option key={ex.executor_id} value={ex.executor_id} disabled={!ex.ready}>
                  {ex.executor_id} [{ex.ready ? ex.status : `UNAVAILABLE: ${ex.status}`}]
                </option>
              ))}
            </select>
          </label>
          <label style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Hidden Task
            <select
              className="select"
              style={{ width: "100%", marginTop: 4 }}
              value={taskName}
              onChange={(e) => {
                const nextT = e.target.value;
                setTaskName(nextT);
                setHiddenPayload(nextT === "morgan_chemistry" ? DEFAULT_CHEM_PAYLOAD : DEFAULT_PARITY_PAYLOAD);
              }}
            >
              <option
                value="subset_parity"
                disabled={selectedExecutor ? !selectedExecutor.supported_tasks.includes("subset_parity") : false}
              >
                subset_parity (4-bit input)
              </option>
              <option
                value="morgan_chemistry"
                disabled={selectedExecutor ? !selectedExecutor.supported_tasks.includes("morgan_chemistry") : false}
              >
                morgan_chemistry (64-bit Morgan)
              </option>
            </select>
          </label>
          <label style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Precision Mode
            <select
              className="select"
              style={{ width: "100%", marginTop: 4 }}
              value={precision}
              onChange={(e) => setPrecision(e.target.value)}
            >
              <option
                value="fp32"
                disabled={selectedExecutor ? !selectedExecutor.supported_precisions.includes("fp32") : false}
              >
                FP32 (Reference)
              </option>
              <option
                value="bf16"
                disabled={selectedExecutor ? !selectedExecutor.supported_precisions.includes("bf16") : false}
              >
                BF16
              </option>
            </select>
          </label>
          <label style={{ fontSize: 12, color: "var(--text-muted)" }}>
            Task Binary Payload
            <input
              className="input mono"
              style={{ width: "100%", marginTop: 4 }}
              value={hiddenPayload}
              onChange={(e) => setHiddenPayload(e.target.value)}
            />
          </label>
        </div>

        {selectedExecutor && selectedExecutor.research_limitations.length > 0 && (
          <div style={{ marginTop: 10, padding: "8px 10px", background: "var(--bg-canvas)", borderRadius: 6, border: "1px solid var(--border-subtle)" }}>
            <span className="badge warn" style={{ marginBottom: 4 }}>Executor Disclosure ({selectedExecutor.executor_id})</span>
            <ul style={{ margin: "4px 0 0 18px", padding: 0, fontSize: 12, color: "var(--text-muted)" }}>
              {selectedExecutor.research_limitations.map((lim) => (
                <li key={lim}>{lim}</li>
              ))}
            </ul>
          </div>
        )}

        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 12 }}>
          <button
            type="button"
            className="btn warn"
            disabled={busy || (selectedExecutor ? !selectedExecutor.ready : false)}
            onClick={() => void dispatchCommand(`pass1 ${hiddenPayload}`)}
          >
            pass1 (One-Shot Hidden Y → Restore A)
          </button>
          <button
            type="button"
            className="btn warn"
            disabled={busy}
            onClick={() => void dispatchCommand("pass2")}
          >
            pass2 (Persistent Hidden Y)
          </button>
          <button
            type="button"
            className="btn primary"
            disabled={busy}
            onClick={() => void dispatchCommand("pass3")}
          >
            pass3 (Deactivate Y &amp; Restore Model A)
          </button>
        </div>

        <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
          <input
            className="input"
            style={{ flex: 1 }}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Send prompt to active Model A (or Hidden Y if pass2 active)..."
            onKeyDown={(e) => {
              if (e.key === "Enter") {
                const p = prompt;
                setPrompt("");
                void dispatchCommand(p);
              }
            }}
          />
          <button
            type="button"
            className="btn primary"
            disabled={busy || !prompt.trim()}
            onClick={() => {
              const p = prompt;
              setPrompt("");
              void dispatchCommand(p);
            }}
          >
            {busy ? "Running..." : "Send"}
          </button>
        </div>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>Execution &amp; Chat Transcript</h2>
        {transcript.length === 0 ? (
          <p style={{ color: "var(--text-muted)", fontSize: 13 }}>No requests sent in this session yet.</p>
        ) : (
          <div style={{ display: "grid", gap: 10 }}>
            {transcript.map((item) => (
              <div
                key={item.id}
                style={{
                  background: "var(--bg-canvas)",
                  border: "1px solid var(--border-subtle)",
                  borderRadius: 8,
                  padding: 12,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                  <strong style={{ color: "var(--accent-cyan)" }}>{item.header}</strong>
                  {item.meta && <span className="mono" style={{ color: "var(--text-muted)" }}>{item.meta}</span>}
                </div>
                <pre className="mono" style={{ margin: "6px 0 0", whiteSpace: "pre-wrap", fontSize: 12 }}>
                  {item.body}
                </pre>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>Model B Comparison Chat (SmolLM2-360M-Instruct — Explicit Benchmark Control Only)</h2>
        <div style={{ display: "flex", gap: 10 }}>
          <input
            className="input"
            style={{ flex: 1 }}
            value={benchPrompt}
            onChange={(e) => setBenchPrompt(e.target.value)}
            placeholder="Explicitly query Model B (unloads Model A when swapped)..."
          />
          <button type="button" className="btn" disabled={busy || !benchPrompt.trim()} onClick={() => void runModelBBenchmark()}>
            Run Benchmark B
          </button>
        </div>
        {benchResult && (
          <pre className="mono" style={{ marginTop: 10, fontSize: 12, whiteSpace: "pre-wrap" }}>
            {benchResult}
          </pre>
        )}
      </div>
    </section>
  );
}
