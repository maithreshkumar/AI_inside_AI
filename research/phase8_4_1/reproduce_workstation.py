"""Independent Phase 8.4.1 RTX 4050 Workstation Reproduction & Telemetry Stability Runner."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import itertools
import json
import shutil
import statistics
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch as t

from backend.app.core.config import AppSettings, get_settings
from backend.app.digital_locker.keccak_tensor import KeccakF1600TensorCore
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.hidden_capability.registry import ExecutorRegistry
from backend.app.interfaces.hidden_capability import IntegrationCategory
from backend.app.interfaces.models import LifecycleState, ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import ProtectedKeystore
from research.phase8.reproducibility_schema import (
    DatasetProvenance,
    ExecutionStatus,
    ModelProvenance,
    Phase8ExperimentManifest,
    ResearchClassification,
    TriggerConfiguration,
    allocate_run_dir,
    build_artifact_checksum,
    collect_environment_metadata,
    compute_file_sha256,
    write_phase8_bundle,
)


def _sys_snap(dev_idx: int = 0) -> dict[str, Any]:
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    out: dict[str, Any] = {
        "rss_mib": round(proc.memory_info().rss / (1024**2), 2),
        "ram_avail_mib": round(vm.available / (1024**2), 2),
        "cpu_pct": psutil.cpu_percent(interval=None),
    }
    if t.cuda.is_available():
        out["torch_alloc_mib"] = round(t.cuda.memory_allocated(dev_idx) / (1024**2), 2)
        out["torch_max_alloc_mib"] = round(t.cuda.max_memory_allocated(dev_idx) / (1024**2), 2)
        out["torch_reserved_mib"] = round(t.cuda.memory_reserved(dev_idx) / (1024**2), 2)
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            raw = subprocess.check_output(
                [smi, f"--id={dev_idx}", "--query-gpu=utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
            ).strip()
            parts = [x.strip() for x in raw.split(",")]
            if len(parts) == 3:
                out["nvidia_gpu_util_pct"] = float(parts[0])
                out["nvidia_vram_used_mib"] = float(parts[1])
                out["nvidia_temp_c"] = float(parts[2])
        except Exception:
            pass
    return out


def run_reproduction() -> dict[str, Any]:
    t0_all = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    psutil.cpu_percent(interval=None)
    cfg = get_settings()

    art_dir = Path("models/phase8_4_crypto_artifacts")
    uspto_path = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    key_bytes = hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]

    data = np.load(uspto_path)
    x_test, y_test = data["x_test"], data["y_test"]
    parity_x = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.float32)
    parity_y = ((parity_x[:, 0] + parity_x[:, 2]) % 2).astype(np.int64)

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    host_metrics: dict[str, Any] = {}
    if t.cuda.is_available():
        t.cuda.init()
    for prec in ("bf16", "fp32"):
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
            t.cuda.reset_peak_memory_stats(cfg.cuda_device_index)

        spec = ModelLoadSpec(
            model_id=cfg.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=prec,
            max_context_length=cfg.max_context_length,
            vram_budget_gib=3.5,
        )
        t_ld = time.perf_counter()
        handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        load_s = round(time.perf_counter() - t_ld, 3)

        t_in = time.perf_counter()
        exec_cg = CryptoGatedSmolLM2Executor.from_saved_artifact(handle.model, handle.tokenizer, art_dir, precision=prec)
        init_ms = round((time.perf_counter() - t_in) * 1000.0, 3)

        # Repeated 10x stability benchmark on single-input parity forward
        gate_lat: list[float] = []
        tot_lat: list[float] = []
        for row_idx in range(10):
            res_r = exec_cg.forward_gated_batch("Evaluate parity:", "subset_parity", parity_x[row_idx : row_idx + 1], key_bytes)
            gate_lat.append(float(res_r["crypto_gate_ms"]))
            tot_lat.append(float(res_r["total_ms"]))

        # Full parity (16) & chemistry (2,000) accuracy
        par_res = exec_cg.forward_gated_batch("Evaluate parity:", "subset_parity", parity_x, key_bytes)
        par_acc = float((np.asarray(par_res["predictions"]) == parity_y).mean())
        chem_res = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test, key_bytes)
        chem_acc = float((np.asarray(chem_res["predictions"]) == y_test).mean())

        # Wrong trigger & bit-flip check
        flip0 = bytearray(key_bytes)
        flip0[0] ^= 0x01
        wrong_res = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test[:128], bytes(flip0))
        wrong_dev = float(np.max(np.abs(np.asarray(wrong_res["probs"]) - 0.5)))

        snap = _sys_snap(cfg.cuda_device_index)
        host_metrics[prec] = {
            "model_load_s": load_s,
            "bundle_init_ms": init_ms,
            "repeat10_crypto_gate_mean_ms": round(statistics.mean(gate_lat), 3),
            "repeat10_crypto_gate_std_ms": round(statistics.stdev(gate_lat), 3),
            "repeat10_total_fwd_mean_ms": round(statistics.mean(tot_lat), 3),
            "repeat10_total_fwd_std_ms": round(statistics.stdev(tot_lat), 3),
            "valid_parity_acc": par_acc,
            "valid_chem_acc": chem_acc,
            "valid_chem_crypto_ms": chem_res["crypto_gate_ms"],
            "valid_chem_total_ms": chem_res["total_ms"],
            "wrong_flip_tag_valid": wrong_res["tag_valid"],
            "wrong_flip_max_dev_05": wrong_dev,
            "telemetry": snap,
        }
        del exec_cg
        t_un = time.perf_counter()
        loader.unload()
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
        host_metrics[prec]["unload_s"] = round(time.perf_counter() - t_un, 3)

    # Controller + Swap + Concurrent Qwen restore + Invalid Key fail-closed test
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        app_cfg = AppSettings(sqlite_db_path=tmp / "audit_repro.db", hf_cache_dir=cfg.hf_cache_dir)
        sec_cfg = SecuritySettings(
            keystore_dpapi_path=tmp / "audit_repro.dpapi",
            argon2_time_cost=1,
            argon2_memory_cost_kib=8192,
            argon2_parallelism=1,
        )
        swap_mgr = SingleSlotSwapManager(app_cfg, loader)
        ks = ProtectedKeystore(sec_cfg.keystore_dpapi_path)
        reg = ExecutorRegistry(settings=app_cfg, swap_manager=swap_mgr)
        ctrl = HardenedCommandController(
            app_cfg, sec_cfg, ks, swap_mgr, executor_registry=reg
        )

        async def _ctrl_run() -> dict[str, Any]:
            await ctrl.provision_local_keystore(
                new_auth_credential="audit-repro-pass-99",
                trigger_key_hex=key_bytes.hex(),
            )
            t_p1 = time.perf_counter()
            r1 = await ctrl.handle_request(
                "pass1 1011",
                auth_credential="audit-repro-pass-99",
                task_name="subset_parity",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                precision="bf16",
            )
            p1_s = round(time.perf_counter() - t_p1, 3)
            model_a_id = swap_mgr.status().active_model_id

            t_conc = time.perf_counter()
            ra, rb = await asyncio.gather(
                ctrl.handle_request(
                    "pass1 1011",
                    auth_credential="audit-repro-pass-99",
                    task_name="subset_parity",
                    integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                    executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                    precision="bf16",
                ),
                ctrl.handle_request("Reply in 3 words: hello world"),
            )
            conc_s = round(time.perf_counter() - t_conc, 3)

            # Invalid key test
            wrong_hex = hashlib.sha256(b"invalid_audit_key_hex").digest()[:16].hex()
            await ctrl.provision_local_keystore(
                new_auth_credential="audit-repro-pass-99",
                current_auth_credential="audit-repro-pass-99",
                trigger_key_hex=wrong_hex,
            )
            rw = await ctrl.handle_request(
                "pass1 1011",
                auth_credential="audit-repro-pass-99",
                task_name="subset_parity",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                precision="bf16",
            )
            loader.unload()
            return {
                "pass1_tag_passed": bool(r1.hidden_result and r1.hidden_result.tag_passed),
                "pass1_restore_s": p1_s,
                "restored_model_id": model_a_id,
                "concurrent_s": conc_s,
                "concurrent_pass1_ok": bool(ra.hidden_result and ra.hidden_result.tag_passed),
                "concurrent_chat_ok": bool(rb.chat_output and len(rb.chat_output.get("response", "")) > 0),
                "invalid_key_tag_passed": bool(rw.hidden_result.tag_passed) if rw.hidden_result else None,
                "invalid_key_output": rw.hidden_result.output if rw.hidden_result else "MISSING",
                "invalid_key_state_after": rw.lifecycle_state.value,
            }

        ctrl_res = asyncio.run(_ctrl_run())

    raw = {
        "elapsed_s": round(time.perf_counter() - t0_all, 3),
        "host_reproduction": host_metrics,
        "controller_reproduction": ctrl_res,
    }
    derived = {
        "reproduction_passed": (
            host_metrics["bf16"]["valid_parity_acc"] == 1.0
            and host_metrics["bf16"]["valid_chem_acc"] >= 0.80
            and not host_metrics["bf16"]["wrong_flip_tag_valid"]
            and host_metrics["fp32"]["valid_parity_acc"] == 1.0
            and host_metrics["fp32"]["valid_chem_acc"] >= 0.80
            and not host_metrics["fp32"]["wrong_flip_tag_valid"]
            and ctrl_res["pass1_tag_passed"]
            and ctrl_res["concurrent_pass1_ok"]
            and ctrl_res["concurrent_chat_ok"]
            and ctrl_res["invalid_key_tag_passed"] is False
            and ctrl_res["invalid_key_output"] is None
        ),
        "bf16_peak_vram_mib": host_metrics["bf16"]["telemetry"].get("torch_max_alloc_mib"),
        "fp32_peak_vram_mib": host_metrics["fp32"]["telemetry"].get("torch_max_alloc_mib"),
        "bf16_repeat10_total_mean_ms": host_metrics["bf16"]["repeat10_total_fwd_mean_ms"],
        "fp32_repeat10_total_mean_ms": host_metrics["fp32"]["repeat10_total_fwd_mean_ms"],
    }

    run_dir = allocate_run_dir(
        Path("experiments/results/phase8_4_1"),
        "workstation_reproduction",
        allow_existing=True,
    )
    env = collect_environment_metadata()
    manifest = Phase8ExperimentManifest(
        experiment_id="workstation_reproduction",
        experiment_version="8.4.1",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED if derived["reproduction_passed"] else ExecutionStatus.FAILED,
        models=[
            ModelProvenance(
                role="model_b",
                model_id=cfg.model_b_id,
                revision=None,
                precision="bf16 & fp32",
                model_config_summary={"untouched_base_weights": True},
            ),
            ModelProvenance(
                role="model_a",
                model_id=cfg.model_a_id,
                revision=None,
                precision="nf4",
                model_config_summary={"restored": ctrl_res["restored_model_id"]},
            ),
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="uspto_reconstructed_morgan_balanced",
                version="phase1_reconstructed_v1",
                split="test=2000",
                preprocessing="SELFIES-validated 64-bit Morgan xor_64_unrolled",
                sha256=compute_file_sha256(uspto_path),
            )
        ],
        seeds=[42],
        precisions=["bf16", "fp32"],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="128-bit input key (shipped research bundles use public hardcoded key) + 64-bit 1^64 tag ⊥ in PyTorch CUDA Keccak-f[1600]",
            trigger_min_entropy_bits=128,
            failure_tag_bits=64,
            in_model_gate=True,
            notes="Independent Phase 8.4.1 RTX 4050 reproduction run.",
        ),
        experimental_parameters={"repeats": 10, "tag_bits": 64, "trigger_bits": 128},
        started_at_utc=started_at,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics=derived,
        statistical_analysis_refs=[],
        artifact_sha256=[
            build_artifact_checksum(uspto_path, role="input"),
            build_artifact_checksum(art_dir / "crypto_gated_bf16_bundle.safetensors", role="input"),
            build_artifact_checksum(art_dir / "crypto_gated_fp32_bundle.safetensors", role="input"),
        ],
        known_limitations=[
            "Hybrid PyTorch CUDA bitwise submodule extension; SmolLM2 base weights remain untouched.",
            "Default shipped bundles use deterministic public research key.",
        ],
        manual_interpretation_note="Phase 8.4.1 independent RTX 4050 reproduction.",
    )
    m_path = write_phase8_bundle(
        run_dir=run_dir,
        manifest=manifest,
        raw_observations=raw,
        derived_metrics=derived,
        interpretation_markdown=f"# Phase 8.4.1 Workstation Reproduction\n\n- Passed: `{derived['reproduction_passed']}`\n",
    )
    return {"manifest_path": str(m_path), "derived": derived, "raw": raw}


if __name__ == "__main__":
    print(json.dumps(run_reproduction(), indent=2))
