"""Read-only empirical experiment artifacts and SQLite results API."""

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api/v1/experiments", tags=["experiments"])


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("")
async def list_experiments(request: Request) -> dict[str, Any]:
    """Return recorded SQLite experiment metadata rows without altering results."""
    with request.app.state.db.connect() as conn:
        rows = conn.execute(
            """
            SELECT id, phase, experiment_type, integration_category, seed, status, created_at
            FROM experiments
            ORDER BY created_at DESC
            """
        ).fetchall()
        audits = conn.execute(
            """
            SELECT id, event_type, outcome, details, created_at
            FROM audit_events
            ORDER BY id DESC
            LIMIT 25
            """
        ).fetchall()
    return {
        "experiments": [dict(r) for r in rows],
        "recent_audits": [dict(a) for a in audits],
    }


@router.get("/artifacts")
async def experiment_artifacts() -> dict[str, Any]:
    """Return compact empirical result files produced during Phases 1-4 (never synthetic)."""
    results_dir = Path("experiments/results")
    p1 = _load_json_if_exists(results_dir / "phase1_summary.json")
    p2 = _load_json_if_exists(results_dir / "phase2_smollm2_baseline.json")
    p3 = _load_json_if_exists(results_dir / "phase3_qwen_swap.json")
    p4 = _load_json_if_exists(results_dir / "phase4_host_integration.json")
    return {
        "phase1_present": p1 is not None,
        "phase2_present": p2 is not None,
        "phase3_present": p3 is not None,
        "phase4_present": p4 is not None,
        "phase1": p1,
        "phase2": p2,
        "phase3": p3,
        "phase4": p4,
    }
