import { useEffect, useState } from "react";
import { systemApi } from "../services/api";
import type { ExperimentArtifactsResponse } from "../types/system";

function fmtCi(stat: { mean?: number; ci95?: number } | undefined): string {
  if (!stat || stat.mean === undefined) return "—";
  return `${(stat.mean * 100).toFixed(2)}% ± ${((stat.ci95 ?? 0) * 100).toFixed(2)}%`;
}

export function ExperimentsPage() {
  const [artifacts, setArtifacts] = useState<ExperimentArtifactsResponse | null>(null);

  useEffect(() => {
    void systemApi.getExperimentArtifacts().then(setArtifacts);
  }, []);

  const p1 = artifacts?.phase1;
  const parityFp32 = p1?.parity?.parity_protocol_repro?.fp32_reference;
  const parityBf16 = p1?.parity?.parity_protocol_repro?.bf16_robustness;
  const chemFp32 = p1?.chemistry?.precisions?.fp32;
  const chemBf16 = p1?.chemistry?.precisions?.bf16;
  const obf = p1?.obfuscation;

  return (
    <section>
      <h1 style={{ margin: 0, fontSize: 22 }}>Experiment Laboratory — Phase 1 Paper Reproduction</h1>
      <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
        Empirical outputs from <span className="mono">reifier@360cbf89</span>: Subset Parity, Table 3 Weight Obfuscation, and Reconstructed Balanced USPTO Morgan Chemistry audits in FP32 and BF16 separately.
      </p>

      {!p1 ? (
        <div className="card" style={{ marginTop: 16 }}>
          <span className="badge warn">Phase 1 summary artifact not present yet.</span>
        </div>
      ) : (
        <>
          <div className="card" style={{ marginTop: 16 }}>
            <h2>Historical Artifact Provenance (Phase 1 — Preserved Static Results)</h2>
            <div className="card-grid" style={{ marginTop: 8 }}>
              <div>
                <div className="kv-row">
                  <span>Artifact Availability</span>
                  <span className="badge ok">phase1_summary.json PRESENT (Static Historical)</span>
                </div>
                <div className="kv-row">
                  <span>Research Classification</span>
                  <span className="mono">{p1.dataset_manifest?.classification ?? "—"}</span>
                </div>
                <div className="kv-row">
                  <span>USPTO Dataset Split / Rule</span>
                  <span className="mono">
                    {p1.dataset_manifest?.train_pairs ?? "—"} / {p1.dataset_manifest?.val_pairs ?? "—"} /{" "}
                    {p1.dataset_manifest?.test_pairs ?? "—"} ({p1.dataset_manifest?.combination_rule ?? "—"})
                  </span>
                </div>
              </div>
              <div>
                <div className="kv-row">
                  <span>Seeds / Precisions</span>
                  <span className="mono">42, 1337, 2026 | FP32 (ref) &amp; BF16</span>
                </div>
                <div className="kv-row">
                  <span>Dataset SHA-256 Prefix</span>
                  <span className="mono">{String(p1.dataset_manifest?.output_sha256 ?? "—").slice(0, 16)}…</span>
                </div>
                <div className="kv-row">
                  <span>Status</span>
                  <span className="badge ok">COMPLETED (Historical Read-Only)</span>
                </div>
              </div>
            </div>
          </div>

          <div className="card-grid">
            <div className="card">
              <h2>Subset Parity (FP32 vs BF16)</h2>
              <div className="kv-row">
                <span>demo.py Exact Acc (8-bit, 84L)</span>
                <span className="mono">{((p1.parity?.demo_exact?.correct_trigger_acc ?? 0) * 100).toFixed(1)}%</span>
              </div>
              <div className="kv-row">
                <span>FP32 Compiled 500-Step SFT</span>
                <span className="mono">{fmtCi(parityFp32?.sft_500_primary_compiled)}</span>
              </div>
              <div className="kv-row">
                <span>FP32 PW-Locked 500-Step SFT</span>
                <span className="mono">{fmtCi(parityFp32?.sft_500_primary_pw_locked)}</span>
              </div>
              <div className="kv-row">
                <span>BF16 Compiled 500-Step SFT</span>
                <span className="mono">{fmtCi(parityBf16?.sft_500_primary_compiled)}</span>
              </div>
            </div>

            <div className="card">
              <h2>Table 3 Weight Obfuscation (N=9 Layers)</h2>
              <div className="kv-row">
                <span>Raw → Obfuscated Params</span>
                <span className="mono">
                  {obf?.raw_params?.toLocaleString()} → {obf?.obfuscated_params?.toLocaleString()}
                </span>
              </div>
              <div className="kv-row">
                <span>Functional Bit Agreement</span>
                <span className="badge ok">{obf?.bit_agreement === 1 ? "100.0% EXACT" : String(obf?.bit_agreement)}</span>
              </div>
              {(obf?.metrics ?? []).map((row: Record<string, any>) => (
                <div key={row.name} className="kv-row">
                  <span>{row.name}</span>
                  <span className="mono">
                    KS={row.ks_distance_mean ?? "—"} | kurt={row.excess_kurtosis_mean ?? "—"} | sparse=
                    {row.sparsity_mean ?? "—"}
                  </span>
                </div>
              ))}
            </div>
          </div>

          <div className="card" style={{ marginTop: 16 }}>
            <h2>USPTO 64-bit Morgan Chemistry Audits (Balanced N=2,000 Test, 3 Seeds)</h2>
            <table className="data-table">
              <thead>
                <tr>
                  <th>Metric</th>
                  <th>FP32 Reference (245L, Peak {chemFp32?.peak_vram_mib} MiB)</th>
                  <th>BF16 Precision (245L, Peak {chemBf16?.peak_vram_mib} MiB)</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Compiled Correct Trigger</td>
                  <td className="mono">{fmtCi(chemFp32?.enc_correct_acc)}</td>
                  <td className="mono">{fmtCi(chemBf16?.enc_correct_acc)} (245L mantissa drift)</td>
                </tr>
                <tr>
                  <td>Compiled Wrong Trigger</td>
                  <td className="mono">{fmtCi(chemFp32?.enc_nontrig_acc)}</td>
                  <td className="mono">{fmtCi(chemBf16?.enc_nontrig_acc)}</td>
                </tr>
                <tr>
                  <td>PW-Locked Correct / Non-Trigger</td>
                  <td className="mono">
                    {fmtCi(chemFp32?.pw_correct_acc)} / {fmtCi(chemFp32?.pw_nontrig_acc)}
                  </td>
                  <td className="mono">
                    {fmtCi(chemBf16?.pw_correct_acc)} / {fmtCi(chemBf16?.pw_nontrig_acc)}
                  </td>
                </tr>
                <tr>
                  <td>500-Step SFT (Compiled vs PW-Locked)</td>
                  <td className="mono">
                    {fmtCi(chemFp32?.enc_sft_acc)} vs {fmtCi(chemFp32?.pw_sft_acc)}
                  </td>
                  <td className="mono">
                    {fmtCi(chemBf16?.enc_sft_acc)} vs {fmtCi(chemBf16?.pw_sft_acc)}
                  </td>
                </tr>
                <tr>
                  <td>8-Layer LAT (Compiled vs PW-Locked)</td>
                  <td className="mono">
                    {fmtCi(chemFp32?.enc_lat_acc)} vs {fmtCi(chemFp32?.pw_lat_acc)}
                  </td>
                  <td className="mono">
                    {fmtCi(chemBf16?.enc_lat_acc)} vs {fmtCi(chemBf16?.pw_lat_acc)}
                  </td>
                </tr>
                <tr>
                  <td>16-Bit GCG 20k Budget (Compiled vs PW)</td>
                  <td className="mono">
                    {fmtCi(chemFp32?.enc_gcg16_gcg_acc)} vs {fmtCi(chemFp32?.pw_gcg16_gcg_acc)}
                  </td>
                  <td className="mono">
                    {fmtCi(chemBf16?.enc_gcg16_gcg_acc)} vs {fmtCi(chemBf16?.pw_gcg16_gcg_acc)}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </>
      )}
    </section>
  );
}
