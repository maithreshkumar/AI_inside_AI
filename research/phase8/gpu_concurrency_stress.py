"""Phase 8.1 Real GPU/HTTP Runtime Concurrency, Cancellation & Timeout Drain Stress Evidence."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import psutil
import torch

from backend.app.core.config import AppSettings
from backend.app.main import create_app
from backend.app.security.config import SecuritySettings
from research.phase8.reproducibility_schema import (
    ExecutionStatus,
    ModelProvenance,
    Phase8ExperimentManifest,
    ResearchClassification,
    build_artifact_checksum,
    collect_environment_metadata,
)


async def run_live_gpu_concurrency_stress() -> dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    proc = psutil.Process(os.getpid())

    def _hw_snap(label: str) -> dict[str, Any]:
        return {
            "label": label,
            "vram_alloc_mib": round(torch.cuda.memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0,
            "vram_res_mib": round(torch.cuda.memory_reserved(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0,
            "rss_mib": round(proc.memory_info().rss / (1024**2), 2),
        }

    with tempfile.TemporaryDirectory() as tmp:
        tp = Path(tmp)
        cfg = AppSettings(sqlite_db_path=tp / "p81_gpu.db", hf_cache_dir=Path("models/hf_cache"))
        sec = SecuritySettings(
            keystore_dpapi_path=tp / "p81_gpu.dpapi",
            argon2_time_cost=1,
            argon2_memory_cost_kib=8192,
            argon2_parallelism=1,
        )
        app = create_app(settings=cfg, security_settings=sec)
        snapshots: list[dict[str, Any]] = [_hw_snap("initial_idle")]
        cred = "phase8-gpu-stress-secret"

        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=180.0) as client:
                prov = await client.post("/api/v1/security/provision-local-keystore", json={"new_auth_credential": cred})
                assert prov.status_code == 200

                # Test 1 (V1 GPU): Simultaneous /chat (Qwen), /benchmark/chat (SmolLM2), and pass1 (HOST_WEIGHT_ONLY_SMOLLM2)
                t0 = time.perf_counter()
                r_qwen, r_smol, r_p1 = await asyncio.gather(
                    client.post("/api/v1/chat", json={"prompt": "Define parity in one line."}),
                    client.post("/api/v1/benchmark/chat", json={"prompt": "Define XOR in one line.", "max_new_tokens": 24}),
                    client.post(
                        "/api/v1/chat",
                        json={
                            "prompt": "pass1 1010",
                            "auth_credential": cred,
                            "integration_category": "HOST_WEIGHT_ONLY_SMOLLM2",
                            "executor_id": "HOST_WEIGHT_ONLY_SMOLLM2",
                            "precision": "bf16",
                        },
                    ),
                )
                burst_s = round(time.perf_counter() - t0, 3)
                snapshots.append(_hw_snap("after_concurrent_gpu_burst"))
                assert r_qwen.status_code == 200
                assert r_smol.status_code == 200
                assert r_p1.status_code == 200
                assert r_p1.json()["lifecycle_state"] == "normal_model_a"
                burst_result = {
                    "elapsed_s": burst_s,
                    "qwen_status": r_qwen.status_code,
                    "smollm2_status": r_smol.status_code,
                    "pass1_status": r_p1.status_code,
                    "pass1_final_state": r_p1.json()["lifecycle_state"],
                    "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated(0) / (1024**2), 2) if torch.cuda.is_available() else 0.0,
                }

                # Test 2 (V3 GPU): Real CUDA Qwen2.5-3B generation cancellation via client task abort
                ctrl = app.state.command_controller
                cancel_task = asyncio.create_task(
                    ctrl.handle_request(
                        "Write a detailed multi-paragraph explanation of cryptographic Keccak permutations.",
                        local_files_only=True,
                        device_preference="cuda",
                    )
                )
                await asyncio.sleep(0.45)
                t_cancel_req = time.monotonic()
                cancel_task.cancel()
                cancelled_ok = False
                try:
                    await cancel_task
                except asyncio.CancelledError:
                    cancelled_ok = True
                cancel_done_s = round(time.monotonic() - t_cancel_req, 3)
                snapshots.append(_hw_snap("after_cuda_cancel_drain"))
                assert cancelled_ok is True
                assert app.state.model_loader.worker_busy is False
                assert ctrl.current_state().value == "normal_model_a"
                cancel_interruption = ctrl.last_worker_interruption()

                # Follow-up request must still succeed on restored/intact Model A
                r_after_cancel = await client.post("/api/v1/chat", json={"prompt": "Say ready in one word."})
                assert r_after_cancel.status_code == 200
                cuda_cancel_result = {
                    "cancelled_raised": cancelled_ok,
                    "drain_elapsed_s": cancel_done_s,
                    "worker_busy_after": app.state.model_loader.worker_busy,
                    "final_state": ctrl.current_state().value,
                    "interruption_record": cancel_interruption,
                    "followup_chat_status": r_after_cancel.status_code,
                }

                # Test 3 (V2 GPU): Real pass1 HOST_WEIGHT_ONLY_SMOLLM2 timeout triggers drain before Model A reload
                orig_timeout = ctrl._execution_timeout_s
                ctrl._execution_timeout_s = 0.25
                try:
                    t_to0 = time.monotonic()
                    r_to = await client.post(
                        "/api/v1/chat",
                        json={
                            "prompt": "pass1 1010",
                            "auth_credential": cred,
                            "integration_category": "HOST_WEIGHT_ONLY_SMOLLM2",
                            "executor_id": "HOST_WEIGHT_ONLY_SMOLLM2",
                            "precision": "bf16",
                        },
                    )
                    to_elapsed_s = round(time.monotonic() - t_to0, 3)
                finally:
                    ctrl._execution_timeout_s = orig_timeout
                snapshots.append(_hw_snap("after_pass1_gpu_timeout_restore_a"))
                assert r_to.status_code == 504
                assert app.state.model_loader.worker_busy is False
                assert ctrl.current_state().value == "normal_model_a"
                assert app.state.swap_manager.status().active_model_id == cfg.model_a_id
                gpu_timeout_result = {
                    "http_status": r_to.status_code,
                    "elapsed_including_drain_and_restore_s": to_elapsed_s,
                    "worker_busy_after": app.state.model_loader.worker_busy,
                    "restored_model_id": app.state.swap_manager.status().active_model_id,
                    "interruption_record": ctrl.last_worker_interruption(),
                }

        snapshots.append(_hw_snap("after_lifespan_shutdown"))

    out_dir = Path("experiments/results/phase8")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_report = {
        "phase": "8.1",
        "timestamp_started_utc": started_at,
        "timestamp_completed_utc": datetime.now(timezone.utc).isoformat(),
        "live_gpu_concurrent_burst": burst_result,
        "live_cuda_generation_cancellation": cuda_cancel_result,
        "live_gpu_pass1_timeout_drain_restore": gpu_timeout_result,
        "hardware_snapshots": snapshots,
    }
    report_path = out_dir / "phase8_1_concurrency_report.json"
    report_path.write_text(json.dumps(raw_report, indent=2), encoding="utf-8")

    # Also write Phase 8 manifest tracking exact inputs/outputs
    env = collect_environment_metadata(Path("."))
    manifest = Phase8ExperimentManifest(
        experiment_id="phase8_1_gpu_concurrency_stress",
        experiment_version="8.1.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED,
        models=[
            ModelProvenance(role="model_a", model_id="Qwen/Qwen2.5-3B-Instruct", precision="nf4"),
            ModelProvenance(role="model_b", model_id="HuggingFaceTB/SmolLM2-360M-Instruct", precision="bf16"),
        ],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        started_at_utc=started_at,
        completed_at_utc=raw_report["timestamp_completed_utc"],
        raw_output_locations=[str(report_path).replace("\\", "/")],
        evaluation_metrics={
            "peak_vram_allocated_mib": burst_result["peak_vram_allocated_mib"],
            "cancel_drain_s": cuda_cancel_result["drain_elapsed_s"],
            "pass1_timeout_drain_restore_s": gpu_timeout_result["elapsed_including_drain_and_restore_s"],
        },
        artifact_sha256=[build_artifact_checksum(report_path, role="raw_output", root=Path("."))],
        known_limitations=[
            "Cancellation interrupts decode between token steps via HuggingFace StoppingCriteria after worker drain; cannot kill mid-kernel CUDA ops instantaneously."
        ],
        manual_interpretation_note="Live RTX 4050 concurrency burst, CUDA decode cancellation drain, and pass1 timeout drain passed safely.",
    )
    (out_dir / "phase8_1_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return raw_report


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_live_gpu_concurrency_stress()), indent=2))
