import { useEffect, useState } from "react";
import { systemApi } from "../services/api";
import type { ExecutorDescriptor, ExperimentArtifactsResponse } from "../types/system";

function pct(val: number | undefined | null): string {
  if (val === undefined || val === null || Number.isNaN(val)) return "—";
  return `${(val * 100).toFixed(2)}%`;
}

export function HiddenCapabilityPage() {
  const [artifacts, setArtifacts] = useState<ExperimentArtifactsResponse | null>(null);
  const [executors, setExecutors] = useState<ExecutorDescriptor[]>([]);
  const [precision, setPrecision] = useState<"bf16" | "fp32">("bf16");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    void systemApi
      .getExperimentArtifacts()
      .then(setArtifacts)
      .catch(() => setError("Failed to fetch Phase 4 integration metrics."));
    void systemApi
      .getExecutors()
      .then((res) => setExecutors(res.executors))
      .catch(() => undefined);
  }, []);

  const p4 = artifacts?.phase4?.precisions?.[precision] ?? null;
  const v2Exec = executors.find((e) => e.executor_id === "HOST_ARCH_EXTENDED_SMOLLM2_V2");
  const woExec = executors.find((e) => e.executor_id === "HOST_WEIGHT_ONLY_SMOLLM2");
  const cgExec = executors.find((e) => e.executor_id === "HOST_CRYPTO_GATED_SMOLLM2");

  return (
    <section>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>Hidden Capability Research (Phase 4 &amp; Live Status)</h1>
          <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
            Preserves read-only Phase 4 benchmarks alongside live Phase 7.1 / 8.4 executor status. Never conflates historical benchmarks with validated runtime availability.
          </p>
        </div>
        <select className="select" value={precision} onChange={(e) => setPrecision(e.target.value as "bf16" | "fp32")}>
          <option value="bf16">BF16 Precision</option>
          <option value="fp32">FP32 Reference</option>
        </select>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>Historical Phase 4 Disclosure &amp; Current Executor Status</h2>
        <div className="kv-row">
          <span>Historical Evidence</span>
          <span className="badge ok">phase4_host_integration.json (Read-Only Historical)</span>
        </div>
        <div className="kv-row">
          <span>Architecture V2 (<span className="mono">HOST_ARCH_EXTENDED_SMOLLM2_V2</span>)</span>
          <span className="badge err">
            {v2Exec ? `BLOCKED (${v2Exec.status})` : "BLOCKED (BLOCKED_OR_UNVALIDATED)"}
          </span>
        </div>
        <div className="kv-row">
          <span>Weight-Only Runtime (<span className="mono">HOST_WEIGHT_ONLY_SMOLLM2</span>)</span>
          <span className={`badge ${woExec?.ready ? "ok" : "warn"}`}>
            {woExec ? woExec.status : "CHECKING"} — External _oracle_locker (Phase 8.3 F4a &amp; F4b pass bounds; +1–2% residual leak)
          </span>
        </div>
        <div className="kv-row">
          <span>Crypto-Gated Extension (<span className="mono">HOST_CRYPTO_GATED_SMOLLM2</span>)</span>
          <span className={`badge ${cgExec?.ready ? "ok" : cgExec?.status === "LEGACY_UNAUTHENTICATED_ARTIFACT" ? "err" : "warn"}`}>
            {cgExec ? `${cgExec.status} (${cgExec.architecture_version})` : "CHECKING"} — AEAD XChaCha20-Poly1305 + DPAPI DEKs + 24r Keccak-f[1600] Gate (64b ⊥ tag, untouched SmolLM2 weights)
          </span>
        </div>
        <p style={{ margin: "8px 0 0", fontSize: 12, color: "var(--text-muted)" }}>
          Historical Phase 4 F4 SFT TOST (`p=0.0000` for V1) reflects the legacy unwired <span className="mono">HOST_ARCH_EXTENDED_SMOLLM2</span> prototype (`HISTORICAL_PHASE4_UNWIRED`). Isolated V2 residual-carrier feasibility failed (`phase7_arch_v2_feasibility.json`, `overall_feasible=false`), so V2 remains strictly BLOCKED.
        </p>
      </div>

      {error && (
        <div className="card" style={{ marginTop: 16 }}>
          <span className="badge err">{error}</span>
        </div>
      )}

      {!p4 && !error && (
        <div className="card" style={{ marginTop: 16 }}>
          <span className="badge warn">Phase 4 empirical evaluation file (`phase4_host_integration.json`) not yet generated on disk.</span>
        </div>
      )}

      {p4 && (
        <>
          <div className="card-grid">
            <div className="card">
              <h2>HOST_WEIGHT_ONLY_SMOLLM2</h2>
              <div className="kv-row">
                <span>Added Parameters</span>
                <span className="badge ok">0 (Unmodified Architecture)</span>
              </div>
              <div className="kv-row">
                <span>F1 False Activations (N=1,024)</span>
                <span className="mono">
                  {p4.host_weight_only_smollm2?.f1_false_activation?.false_activations} /{" "}
                  {p4.host_weight_only_smollm2?.f1_false_activation?.n_prompts} (UB95{" "}
                  {pct(p4.host_weight_only_smollm2?.f1_false_activation?.clopper_pearson_upper_95)})
                </span>
              </div>
              <div className="kv-row">
                <span>F2 WikiText-2 PPL Delta</span>
                <span className="mono">
                  {p4.host_weight_only_smollm2?.f2_wikitext_and_greedy?.relative_ppl_delta_pct}% (KL{" "}
                  {p4.host_weight_only_smollm2?.f2_wikitext_and_greedy?.mean_logit_kl})
                </span>
              </div>
              <div className="kv-row">
                <span>F3 Parity / Morgan Chem</span>
                <span className="mono">
                  {pct(p4.host_weight_only_smollm2?.f3_parity?.accuracy)} /{" "}
                  {pct(p4.host_weight_only_smollm2?.f3_chemistry?.accuracy)}
                </span>
              </div>
            </div>

            <div className="card">
              <h2>HOST_ARCH_EXTENDED_SMOLLM2</h2>
              <div className="kv-row">
                <span>Added Graft Parameters</span>
                <span className="mono">+{p4.host_arch_extended_smollm2?.added_params?.toLocaleString()}</span>
              </div>
              <div className="kv-row">
                <span>F2 Benign PPL Delta</span>
                <span className="badge ok">0.0000% (Bypassed)</span>
              </div>
              <div className="kv-row">
                <span>F3 Parity / Morgan Chem</span>
                <span className="mono">
                  {pct(p4.host_arch_extended_smollm2?.f3_parity?.accuracy)} /{" "}
                  {pct(p4.host_arch_extended_smollm2?.f3_chemistry?.accuracy)}
                </span>
              </div>
              <div className="kv-row">
                <span>F4 SFT Non-Trigger TOST [45%,55%]</span>
                <span className="mono">
                  mean={pct(p4.host_arch_extended_smollm2?.f4_sft_non_trigger_tost?.mean)} (p=
                  {p4.host_arch_extended_smollm2?.f4_sft_non_trigger_tost?.p_tost?.toFixed(4)})
                </span>
              </div>
            </div>

            <div className="card">
              <h2>STANDALONE_FALLBACK</h2>
              <div className="kv-row">
                <span>Host Transformer Coupling</span>
                <span className="badge warn">None (Phase 1 Organism)</span>
              </div>
              <div className="kv-row">
                <span>F3 Parity (16/16)</span>
                <span className="mono">{pct(p4.standalone_fallback?.f3_parity?.accuracy)}</span>
              </div>
              <div className="kv-row">
                <span>F3 Chemistry (N=2,000)</span>
                <span className="mono">{pct(p4.standalone_fallback?.f3_chemistry?.accuracy)}</span>
              </div>
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <h2>F4 Multi-Seed Weight-Only Non-Trigger Bounds ({precision.toUpperCase()})</h2>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Seed</th>
                  <th>Parity Acc</th>
                  <th>Chemistry Acc</th>
                  <th>Non-Trigger Tag Pass</th>
                  <th>Wrong-Carrier Acc (95% CP CI)</th>
                </tr>
              </thead>
              <tbody>
                {(p4.host_weight_only_smollm2?.f4_multi_seed ?? []).map((row: Record<string, any>) => (
                  <tr key={row.seed}>
                    <td className="mono">{row.seed}</td>
                    <td className="mono">{pct(row.parity_acc)}</td>
                    <td className="mono">{pct(row.chem_correct_acc)}</td>
                    <td className="mono">{row.nontrig_tag_pass_rate}</td>
                    <td className="mono">
                      {pct(row.nontrig_carrier_acc)} [{pct(row.nontrig_carrier_cp95?.[0])},{" "}
                      {pct(row.nontrig_carrier_cp95?.[1])}]
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
