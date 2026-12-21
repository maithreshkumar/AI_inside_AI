"""Sequential orchestrator running Phase 8.3 Stages B, D, A1-A3, A4+C safely on RTX 4050."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from research.phase8.reproducibility_schema import (
    Phase8ExperimentManifest,
    verify_artifact_checksums,
)
from research.phase8_3.config import PHASE8_3_RESULTS_DIR, SUBDIRS, ensure_phase8_3_dirs
from research.phase8_3.prompt_benchmark import run_prompt_paraphrase_benchmark
from research.phase8_3.run_host_multiseed_and_f4a import run_host_multiseed_and_f4a
from research.phase8_3.run_multiseed_standalone import run_standalone_multiseed_suite
from research.phase8_3.run_wikitext2_f4b import run_wikitext2_f4b


def run_all_phase8_3() -> dict[str, Any]:
    """Execute all Phase 8.3 stages sequentially under strict single-slot GPU discipline."""
    ensure_phase8_3_dirs()
    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    stages: dict[str, Any] = {}
    for name, fn in [
        ("stage_b_prompt_stability", run_prompt_paraphrase_benchmark),
        ("stage_d_f4b_wikitext2_nll", run_wikitext2_f4b),
        ("stage_a1_a3_standalone_10seed", run_standalone_multiseed_suite),
        ("stage_a4_c_host_10seed_f4a", run_host_multiseed_and_f4a),
    ]:
        print(f"[phase8_3] Starting {name}...", file=sys.stderr, flush=True)
        res = fn()
        manifest_obj = Phase8ExperimentManifest.model_validate_json(
            Path(res["manifest_path"]).read_text(encoding="utf-8")
        )
        chk = verify_artifact_checksums(manifest_obj, base_dir=Path("."))
        stages[name] = {
            "run_dir": res["run_dir"],
            "manifest_path": res["manifest_path"],
            "verified_checksums": len(chk),
            "derived": res["derived"],
        }

    summary = {
        "phase": "8.3",
        "timestamp_started_utc": started,
        "timestamp_completed_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": round(time.perf_counter() - t0, 3),
        "stages": stages,
    }
    out_path = SUBDIRS["analysis"] / "phase8_3_consolidated_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_all_phase8_3(), indent=2))
