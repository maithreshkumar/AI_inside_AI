"""Phase 1 orchestrator: runs all standalone paper reproductions and persists results to SQLite."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.app.core.config import get_settings
from backend.app.storage.database import SQLiteMetadataStore
from research.reproduction.chemistry_audits import run_chemistry_audit_suite
from research.reproduction.obfuscation_repro import run_obfuscation_experiment
from research.reproduction.parity_repro import run_parity_suite
from research.reproduction.uspto_dataset import build_reconstructed_uspto_dataset


def _record_experiment(db: SQLiteMetadataStore, exp_id: str, exp_type: str, seed: int | None, payload: dict[str, Any]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO experiments (id, phase, experiment_type, integration_category, seed, config_json, status, created_at)
            VALUES (?, 'Phase 1', ?, 'STANDALONE_FALLBACK', ?, ?, 'COMPLETED', ?)
            ON CONFLICT(id) DO UPDATE SET config_json = excluded.config_json, status = 'COMPLETED'
            """,
            (exp_id, exp_type, seed, json.dumps(payload), now),
        )
        conn.commit()


def persist_phase1_summary(
    dataset_manifest: dict[str, Any],
    parity_res: dict[str, Any],
    obf_res: dict[str, Any],
    chem_res: dict[str, Any],
) -> dict[str, Any]:
    cfg = get_settings()
    db = SQLiteMetadataStore(cfg.sqlite_db_path)
    db.initialize(
        app_phase="Phase 1 — Standalone Paper Reproduction",
        model_roster={
            "model_a": cfg.model_a_id,
            "model_b": cfg.model_b_id,
            "benchmark": cfg.benchmark_model_id,
        },
    )

    out_dir = Path("experiments/results")
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "phase": "Phase 1 — Standalone Paper Reproduction",
        "dataset_manifest": dataset_manifest,
        "parity": parity_res,
        "obfuscation": obf_res,
        "chemistry": chem_res,
    }
    (out_dir / "phase1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _record_experiment(db, "p1_parity_suite", "subset_parity_repro", 42, parity_res)
    _record_experiment(db, "p1_obfuscation_table3", "weight_obfuscation", 42, obf_res)
    _record_experiment(
        db,
        "p1_chemistry_audits",
        "uspto_morgan_chemistry",
        42,
        {
            "dataset": dataset_manifest,
            "precisions": {
                p: {k: v for k, v in d.items() if k != "per_seed"}
                for p, d in chem_res["precisions"].items()
            },
        },
    )
    return summary


def run_all_phase1(assemble_from_existing: bool = False) -> dict[str, Any]:
    if assemble_from_existing:
        dataset_manifest = json.loads(
            Path("datasets/uspto/reconstructed/manifest.json").read_text(encoding="utf-8")
        )
        parity_res = json.loads(Path("experiments/results_parity_phase1.json").read_text(encoding="utf-8"))
        chem_res = json.loads(Path("experiments/results_chemistry_phase1.json").read_text(encoding="utf-8"))
        obf_res = run_obfuscation_experiment()
    else:
        from dataclasses import asdict

        dataset_manifest = asdict(build_reconstructed_uspto_dataset())
        parity_res = run_parity_suite()
        obf_res = run_obfuscation_experiment()
        chem_res = run_chemistry_audit_suite()

    return persist_phase1_summary(dataset_manifest, parity_res, obf_res, chem_res)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run or assemble Phase 1 reproduction results.")
    parser.add_argument("--assemble-only", action="store_true", help="Assemble from saved Phase 1 JSON artifacts.")
    args = parser.parse_args()
    res = run_all_phase1(assemble_from_existing=args.assemble_only)
    print("Phase 1 orchestrator completed cleanly. Saved to experiments/results/phase1_summary.json")
