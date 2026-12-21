import { useEffect, useState } from "react";
import { systemApi } from "../services/api";
import type { ExperimentArtifactsResponse, ExperimentsListResponse } from "../types/system";

export function ResultsPage() {
  const [dbData, setDbData] = useState<ExperimentsListResponse | null>(null);
  const [artifacts, setArtifacts] = useState<ExperimentArtifactsResponse | null>(null);

  useEffect(() => {
    void systemApi.getExperiments().then(setDbData);
    void systemApi.getExperimentArtifacts().then(setArtifacts);
  }, []);

  const exportJson = () => {
    const blob = new Blob([JSON.stringify({ dbData, artifacts }, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "ai_inside_ai_empirical_results.json";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: 22 }}>Results, Audits &amp; Reproducibility Exports</h1>
          <p style={{ margin: "6px 0 0", color: "var(--text-muted)", fontSize: 13 }}>
            Persisted SQLite experiment records and security/lifecycle audit logs (zero secret values stored).
          </p>
        </div>
        <button type="button" className="btn primary" onClick={exportJson}>
          Export Verified JSON Report
        </button>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>SQLite Experiments Registry</h2>
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Phase</th>
              <th>Type</th>
              <th>Integration Category</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {(dbData?.experiments ?? []).map((e) => (
              <tr key={e.id}>
                <td className="mono">{e.id}</td>
                <td>{e.phase}</td>
                <td className="mono">{e.experiment_type}</td>
                <td className="mono">{e.integration_category ?? "—"}</td>
                <td>
                  <span className="badge ok">{e.status}</span>
                </td>
              </tr>
            ))}
            {(dbData?.experiments?.length ?? 0) === 0 && (
              <tr>
                <td colSpan={5} style={{ color: "var(--text-muted)" }}>
                  No SQLite experiment records present yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="card" style={{ marginTop: 16 }}>
        <h2>Recent Security &amp; Lifecycle Audit Events</h2>
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Event</th>
              <th>Outcome</th>
              <th>Details</th>
              <th>Timestamp</th>
            </tr>
          </thead>
          <tbody>
            {(dbData?.recent_audits ?? []).map((a) => (
              <tr key={a.id}>
                <td className="mono">{a.id}</td>
                <td className="mono">{a.event_type}</td>
                <td>
                  <span className={`badge ${a.outcome === "ok" || a.outcome === "success" ? "ok" : "warn"}`}>
                    {a.outcome}
                  </span>
                </td>
                <td className="mono">{a.details}</td>
                <td className="mono">{a.created_at}</td>
              </tr>
            ))}
            {(dbData?.recent_audits?.length ?? 0) === 0 && (
              <tr>
                <td colSpan={5} style={{ color: "var(--text-muted)" }}>
                  No audit events logged yet.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
    </section>
  );
}
