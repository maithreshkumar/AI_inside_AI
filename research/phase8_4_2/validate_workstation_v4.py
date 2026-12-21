"""Phase 8.4.2 Live RTX 4050 Workstation Validation: v4 XChaCha20-Poly1305 AEAD + DPAPI + Replay Guard."""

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
from safetensors import safe_open

from backend.app.core.config import AppSettings, get_settings
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.interfaces.hidden_capability import IntegrationCategory
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.replay_guard import ArtifactReplayGuard
from backend.app.security.secret_store import ProtectedKeystore
from backend.app.hidden_capability.registry import ExecutorRegistry
from backend.app.storage.database import SQLiteMetadataStore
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
from scripts.migrate_phase8_4_to_v4 import migrate_legacy_bundle_to_v4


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


def run_validation() -> dict[str, Any]:
    t0_all = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    psutil.cpu_percent(interval=None)
    cfg = get_settings()

    v4_art_dir = Path("models/phase8_4_2_crypto_artifacts")
    v3_art_dir = Path("models/phase8_4_crypto_artifacts")
    uspto_path = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    legacy_public_demo_key_bytes = hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]

    data = np.load(uspto_path)
    x_test, y_test = data["x_test"], data["y_test"]
    parity_x = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.float32)
    parity_y = ((parity_x[:, 0] + parity_x[:, 2]) % 2).astype(np.int64)

    real_ks = ProtectedKeystore(Path("models/keystore.dpapi"))
    rec_real = real_ks.load()
    if not rec_real.trigger_key_hex:
        raise RuntimeError("DPAPI keystore does not contain a provisioned trigger_key_hex.")
    trigger_key_bytes = bytes.fromhex(rec_real.trigger_key_hex)
    del rec_real
    real_db = SQLiteMetadataStore(cfg.sqlite_db_path)
    real_db.initialize("Phase 8.4.2 Validation", {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})
    real_rg = ArtifactReplayGuard(real_db)

    # Measure two-time-pad non-reuse across real v4 bf16 vs fp32 bundles on disk
    with safe_open(str(v4_art_dir / "crypto_gated_bf16_v4.safetensors"), framework="pt", device="cpu") as fb:
        ct_bf16 = fb.get_tensor("c_payload").numpy()
    with safe_open(str(v4_art_dir / "crypto_gated_fp32_v4.safetensors"), framework="pt", device="cpu") as ff:
        ct_fp32 = ff.get_tensor("c_payload").numpy()
    v4_zero_coincidence = round(float(np.mean((ct_bf16 ^ ct_fp32) == 0)), 6)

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

        man_obj = json.loads((v4_art_dir / f"crypto_gated_{prec}_v4_manifest.json").read_text(encoding="utf-8"))
        t_unseal0 = time.perf_counter()
        _dek_tmp = real_ks.get_artifact_dek(
            man_obj["key_id"],
            expected_precision=prec,
            expected_model_id=man_obj["model_id"],
            expected_key_version=man_obj["key_version"],
        )
        dpapi_unseal_ms = round((time.perf_counter() - t_unseal0) * 1000.0, 3)
        for i in range(len(_dek_tmp)):
            _dek_tmp[i] = 0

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
        exec_cg = CryptoGatedSmolLM2Executor.from_saved_artifact(
            handle.model,
            handle.tokenizer,
            v4_art_dir,
            precision=prec,
            keystore=real_ks,
            replay_guard=real_rg,
            expected_model_id=man_obj["model_id"],
            expected_model_revision=man_obj.get("model_revision"),
        )
        init_ms = round((time.perf_counter() - t_in) * 1000.0, 3)

        gate_lat: list[float] = []
        tot_lat: list[float] = []
        for row_idx in range(10):
            r = exec_cg.forward_gated_batch("Evaluate parity:", "subset_parity", parity_x[row_idx : row_idx + 1], trigger_key_bytes)
            gate_lat.append(float(r["crypto_gate_ms"]))
            tot_lat.append(float(r["total_ms"]))

        par_res = exec_cg.forward_gated_batch("Evaluate parity:", "subset_parity", parity_x, trigger_key_bytes)
        par_acc = float((np.asarray(par_res["predictions"]) == parity_y).mean())
        chem_res = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test, trigger_key_bytes)
        chem_acc = float((np.asarray(chem_res["predictions"]) == y_test).mean())

        flip0 = bytearray(trigger_key_bytes)
        flip0[0] ^= 0x01
        wrong_res = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test[:128], bytes(flip0))
        wrong_dev = float(np.max(np.abs(np.asarray(wrong_res["probs"]) - 0.5)))

        legacy_pub_res = exec_cg.forward_gated_batch(
            "Evaluate parity:", "subset_parity", parity_x, legacy_public_demo_key_bytes
        )
        legacy_pub_rejected = (not legacy_pub_res["tag_valid"]) and float(
            np.max(np.abs(np.asarray(legacy_pub_res["probs"]) - 0.5))
        ) == 0.0

        snap = _sys_snap(cfg.cuda_device_index)
        sec_state = dict(exec_cg.artifact_security_state)
        exec_cg.clear_ephemeral_buffers()
        host_metrics[prec] = {
            "key_id": man_obj["key_id"],
            "bundle_id": man_obj["bundle_id"],
            "dpapi_unseal_ms": dpapi_unseal_ms,
            "aead_decrypt_ms": sec_state.get("aead_decrypt_ms"),
            "bundle_init_total_ms": init_ms,
            "model_load_s": load_s,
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
            "legacy_public_demo_key_rejected": legacy_pub_rejected,
            "auth_status": sec_state.get("auth_status"),
            "replay_checked": sec_state.get("replay_checked"),
            "telemetry": snap,
        }
        del exec_cg
        t_un = time.perf_counter()
        loader.unload()
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
        host_metrics[prec]["unload_s"] = round(time.perf_counter() - t_un, 3)

    # Controller + Swap + Concurrent Qwen restore + Invalid Key + DEK provisioning timing + v3->v4 migration test
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        val_dpapi = tmp / "val_v4.dpapi"
        shutil.copy2("models/keystore.dpapi", val_dpapi)
        ks_tmp = ProtectedKeystore(val_dpapi)

        t_prov0 = time.perf_counter()
        prov_bench = ks_tmp.provision_artifact_dek(precision="fp32", model_id="benchmark/synthetic")
        dek_provision_ms = round((time.perf_counter() - t_prov0) * 1000.0, 3)

        # Migration smoke benchmark on v3 -> tmp v4 without touching v3 source
        v3_fp32_sha_before = compute_file_sha256(v3_art_dir / "crypto_gated_fp32_bundle.safetensors")
        mig_ks = ProtectedKeystore(tmp / "mig.dpapi")
        mig_db = SQLiteMetadataStore(tmp / "mig.db")
        mig_db.initialize("Migration Check", {"model_b": cfg.model_b_id})
        mig_rg = ArtifactReplayGuard(mig_db)
        mig_report = migrate_legacy_bundle_to_v4(
            legacy_dir=v3_art_dir,
            target_dir=tmp / "migrated_v4",
            precision="fp32",
            legacy_key_bytes=legacy_public_demo_key_bytes,
            authorize_migration=True,
            keystore=mig_ks,
            replay_guard=mig_rg,
            db=mig_db,
        )
        v3_fp32_sha_after = compute_file_sha256(v3_art_dir / "crypto_gated_fp32_bundle.safetensors")

        app_cfg = AppSettings(sqlite_db_path=tmp / "val_v4.db", hf_cache_dir=cfg.hf_cache_dir)
        sec_cfg = SecuritySettings(
            keystore_dpapi_path=val_dpapi,
            argon2_time_cost=1,
            argon2_memory_cost_kib=8192,
            argon2_parallelism=1,
        )
        val_db = SQLiteMetadataStore(app_cfg.sqlite_db_path)
        val_db.initialize("Phase 8.4.2 Controller Validation", {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})
        val_rg = ArtifactReplayGuard(val_db)
        swap_mgr = SingleSlotSwapManager(app_cfg, loader, db=val_db)
        reg = ExecutorRegistry(settings=app_cfg, swap_manager=swap_mgr, keystore=ks_tmp, replay_guard=val_rg)
        ctrl = HardenedCommandController(app_cfg, sec_cfg, ks_tmp, swap_mgr, db=val_db, executor_registry=reg)

        async def _ctrl_run() -> dict[str, Any]:
            rec_copy = ks_tmp.load()
            rec_copy.auth_hashes = {
                "operator": ctrl._authenticator.hash_credential("val-v4-op-pass-99")
            }
            rec_copy.trigger_key_hex = trigger_key_bytes.hex()
            ks_tmp.save(rec_copy)
            t_p1 = time.perf_counter()
            r1 = await ctrl.handle_request(
                "pass1 1011",
                auth_credential="val-v4-op-pass-99",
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
                    auth_credential="val-v4-op-pass-99",
                    task_name="subset_parity",
                    integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                    executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                    precision="bf16",
                ),
                ctrl.handle_request("Reply in 3 words: hello world"),
            )
            conc_s = round(time.perf_counter() - t_conc, 3)

            wrong_hex = hashlib.sha256(b"invalid_v4_key_hex").digest()[:16].hex()
            await ctrl.provision_local_keystore(
                new_auth_credential="val-v4-op-pass-99",
                current_auth_credential="val-v4-op-pass-99",
                trigger_key_hex=wrong_hex,
            )
            rw = await ctrl.handle_request(
                "pass1 1011",
                auth_credential="val-v4-op-pass-99",
                task_name="subset_parity",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                precision="bf16",
            )
            loader.unload()
            return {
                "dek_provision_ms": dek_provision_ms,
                "benchmark_key_id": prov_bench["key_id"],
                "pass1_tag_passed": bool(r1.hidden_result and r1.hidden_result.tag_passed),
                "pass1_restore_s": p1_s,
                "restored_model_id": model_a_id,
                "concurrent_s": conc_s,
                "concurrent_pass1_ok": bool(ra.hidden_result and ra.hidden_result.tag_passed),
                "concurrent_chat_ok": bool(rb.chat_output and len(rb.chat_output.get("response", "")) > 0),
                "invalid_key_tag_passed": bool(rw.hidden_result.tag_passed) if rw.hidden_result else None,
                "invalid_key_output": rw.hidden_result.output if rw.hidden_result else "MISSING",
                "invalid_key_state_after": rw.lifecycle_state.value,
                "v3_preserved_after_migration_test": (v3_fp32_sha_before == v3_fp32_sha_after),
                "migration_v4_test_passed": bool(mig_report.get("migrated")),
            }

        ctrl_res = asyncio.run(_ctrl_run())

    raw = {
        "elapsed_s": round(time.perf_counter() - t0_all, 3),
        "v4_bf16_vs_fp32_ciphertext_zero_coincidence": v4_zero_coincidence,
        "host_validation": host_metrics,
        "controller_validation": ctrl_res,
    }
    derived = {
        "validation_passed": (
            host_metrics["bf16"]["valid_parity_acc"] == 1.0
            and host_metrics["bf16"]["valid_chem_acc"] >= 0.80
            and not host_metrics["bf16"]["wrong_flip_tag_valid"]
            and host_metrics["bf16"]["legacy_public_demo_key_rejected"]
            and host_metrics["bf16"]["auth_status"] == "AUTH_VERIFIED"
            and host_metrics["fp32"]["valid_parity_acc"] == 1.0
            and host_metrics["fp32"]["valid_chem_acc"] >= 0.80
            and not host_metrics["fp32"]["wrong_flip_tag_valid"]
            and host_metrics["fp32"]["legacy_public_demo_key_rejected"]
            and host_metrics["fp32"]["auth_status"] == "AUTH_VERIFIED"
            and v4_zero_coincidence < 0.05
            and ctrl_res["pass1_tag_passed"]
            and ctrl_res["concurrent_pass1_ok"]
            and ctrl_res["concurrent_chat_ok"]
            and ctrl_res["invalid_key_tag_passed"] is False
            and ctrl_res["invalid_key_output"] is None
            and ctrl_res["v3_preserved_after_migration_test"]
            and ctrl_res["migration_v4_test_passed"]
        ),
        "bf16_dpapi_unseal_ms": host_metrics["bf16"]["dpapi_unseal_ms"],
        "fp32_dpapi_unseal_ms": host_metrics["fp32"]["dpapi_unseal_ms"],
        "bf16_aead_decrypt_ms": host_metrics["bf16"]["aead_decrypt_ms"],
        "fp32_aead_decrypt_ms": host_metrics["fp32"]["aead_decrypt_ms"],
        "bf16_peak_vram_mib": host_metrics["bf16"]["telemetry"].get("torch_max_alloc_mib"),
        "fp32_peak_vram_mib": host_metrics["fp32"]["telemetry"].get("torch_max_alloc_mib"),
        "bf16_repeat10_total_mean_ms": host_metrics["bf16"]["repeat10_total_fwd_mean_ms"],
        "fp32_repeat10_total_mean_ms": host_metrics["fp32"]["repeat10_total_fwd_mean_ms"],
        "v4_bf16_vs_fp32_zero_coincidence": v4_zero_coincidence,
        "dek_provision_ms": dek_provision_ms,
    }

    run_dir = allocate_run_dir(
        Path("experiments/results/phase8_4_2"),
        "workstation_v4_validation",
        allow_existing=True,
    )
    env = collect_environment_metadata()
    manifest = Phase8ExperimentManifest(
        experiment_id="workstation_v4_validation",
        experiment_version="8.4.2",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED if derived["validation_passed"] else ExecutionStatus.FAILED,
        models=[
            ModelProvenance(
                role="model_b",
                model_id=cfg.model_b_id,
                revision=None,
                precision="bf16 & fp32",
                model_config_summary={"untouched_base_weights": True, "aead": "XChaCha20-Poly1305"},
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
            trigger_scheme="Outer XChaCha20-Poly1305 AEAD (256-bit CSPRNG DEK via DPAPI + 192-bit CSPRNG nonce + Canonical AAD + SQLite Replay Guard) + Inner PyTorch CUDA Keccak-f[1600] 24r Gate (128-bit trigger key, 64-bit 1^64 ⊥ tag)",
            trigger_min_entropy_bits=128,
            failure_tag_bits=64,
            in_model_gate=True,
            notes="Phase 8.4.2 live RTX 4050 workstation validation of v4 AEAD artifacts.",
        ),
        experimental_parameters={"repeats": 10, "aead": "XChaCha20-Poly1305", "nonce_bits": 192, "tag_bits": 128},
        started_at_utc=started_at,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics=derived,
        statistical_analysis_refs=[],
        artifact_sha256=[
            build_artifact_checksum(uspto_path, role="input"),
            build_artifact_checksum(v4_art_dir / "crypto_gated_bf16_v4.safetensors", role="input"),
            build_artifact_checksum(v4_art_dir / "crypto_gated_fp32_v4.safetensors", role="input"),
            build_artifact_checksum(v3_art_dir / "crypto_gated_bf16_bundle.safetensors", role="reference_legacy"),
            build_artifact_checksum(v3_art_dir / "crypto_gated_fp32_bundle.safetensors", role="reference_legacy"),
        ],
        known_limitations=[
            "DPAPI CurrentUser scope does not stop same-user memory extraction once DEK is unsealed.",
            "SQLite replay guard detects local downgrade/substitution when DB state is intact; simultaneous disk+DB snapshot rollback cannot be stopped locally.",
            "Outer XChaCha20-Poly1305 AEAD & Keystore/ReplayGuard are Phase 8.4.2 engineering extensions wrapping the inner research gate.",
        ],
        manual_interpretation_note="Phase 8.4.2 live RTX 4050 v4 AEAD validation run.",
    )
    m_path = write_phase8_bundle(
        run_dir=run_dir,
        manifest=manifest,
        raw_observations=raw,
        derived_metrics=derived,
        interpretation_markdown=f"# Phase 8.4.2 Workstation v4 AEAD Validation\n\n- Passed: `{derived['validation_passed']}`\n",
    )
    return {"manifest_path": str(m_path), "derived": derived, "raw": raw}


if __name__ == "__main__":
    print(json.dumps(run_validation(), indent=2))
