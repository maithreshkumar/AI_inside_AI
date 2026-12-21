"""Stage E & F Research, Security, Failure-Tag, Host & RTX 4050 Workstation Validation."""

from __future__ import annotations

import asyncio
import gc
import hashlib
import itertools
import json
import shutil
import statistics
import struct
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch as t
from reifier.examples.keccak import Keccak as ReifierKeccak
from safetensors.torch import load_file

from backend.app.core.config import AppSettings, get_settings
from backend.app.digital_locker.keccak_tensor import KECCAK_RC_U64, KeccakF1600TensorCore, rotl64_i64, u64_to_i64
from backend.app.hidden_capability.crypto_gated_executor import (
    CryptoGatedSmolLM2Executor,
    bits_to_key_bytes,
    key_bytes_to_bits,
)
from backend.app.interfaces.hidden_capability import HiddenActivationDuration, HiddenExecutionRequest, IntegrationCategory
from backend.app.interfaces.models import LifecycleState, ModelLoadSpec, ModelRole
from backend.app.models.hooks import HookCollector
from backend.app.models.loader import TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import ProtectedKeystore
from backend.app.hidden_capability.registry import ExecutorRegistry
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


def _gpu_snap(dev_idx: int = 0) -> dict[str, Any]:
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


def run_stage_e_f_validation() -> dict[str, Any]:
    """Execute complete Stage E cryptographic/trigger/⊥ tests & Stage F RTX 4050 measurements."""
    t_all0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    psutil.cpu_percent(interval=None)

    cfg = get_settings()
    art_dir = Path("models/phase8_4_crypto_artifacts")
    uspto_path = Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    run_dir = allocate_run_dir(Path("experiments/results/phase8_4"), "phase8_4_validation")

    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    core = KeccakF1600TensorCore().to(dev)

    # 1. Stage E.1 Cryptographic correctness (shifts, FIPS 202 vectors, Reifier RC alignment, isolated latency/VRAM)
    if t.cuda.is_available():
        t.cuda.init()
        t.cuda.reset_peak_memory_stats(cfg.cuda_device_index)

    t_iso0 = time.perf_counter()
    shift_errs = 0
    for s in range(64):
        for v in (0, 1, (1 << 63), (1 << 64) - 1, 0x0123456789ABCDEF):
            ref = ((v << s) | (v >> (64 - s))) & ((1 << 64) - 1) if s > 0 else v
            ten = t.tensor([u64_to_i64(v)], dtype=t.int64, device=dev)
            if (int(rotl64_i64(ten, s).cpu().item()) & ((1 << 64) - 1)) != ref:
                shift_errs += 1

    rk6 = ReifierKeccak(log_w=6, n=24)
    rk_rcs = [int(bits, 2) for bits in rk6.get_round_constants()]
    rc_match_reifier = rk_rcs == list(KECCAK_RC_U64)

    nist_ok = True
    for msg, out_b in [(b"", 64), (b"abc", 64), (bytes(range(16)), 512), (bytes((i * 7) % 251 for i in range(167)), 64)]:
        ref = hashlib.shake_128(msg).digest(out_b)
        got = bytes(core.shake128_bytes(t.tensor(list(msg), dtype=t.uint8, device=dev).unsqueeze(0), out_b)[0].cpu().tolist())
        nist_ok = nist_ok and (got == ref)

    k200_key = hashlib.sha256(b"isolated_200_blk").digest()[:16]
    k200_ref = b"".join(hashlib.shake_128(k200_key + struct.pack("<I", i)).digest(168) for i in range(200))
    k200_got = bytes(core.shake128_ctr_bytes(t.tensor(list(k200_key), dtype=t.uint8, device=dev).unsqueeze(0), 200 * 168)[0].cpu().tolist())
    ctr_200_ok = k200_got == k200_ref

    # Isolated crypto latency stability (10 repeats for 338 KB payload on CUDA without SmolLM2)
    iso_latencies = []
    for _ in range(10):
        t_c0 = time.perf_counter()
        _ = core.shake128_bytes(t.tensor(list(k200_key), dtype=t.uint8, device=dev).unsqueeze(0), 8)
        _ = core.shake128_ctr_bytes(t.tensor(list(k200_key), dtype=t.uint8, device=dev).unsqueeze(0), 338000)
        if dev.type == "cuda":
            t.cuda.synchronize()
        iso_latencies.append((time.perf_counter() - t_c0) * 1000.0)
    iso_snap = _gpu_snap(cfg.cuda_device_index)
    isolated_crypto_bench = {
        "elapsed_s": round(time.perf_counter() - t_iso0, 3),
        "shift_mismatches": shift_errs,
        "reifier_logw6_24r_rc_match": rc_match_reifier,
        "nist_shake128_vectors_ok": nist_ok,
        "parallel_ctr_200_blocks_ok": ctr_200_ok,
        "mean_338kb_verify_decrypt_ms": round(statistics.mean(iso_latencies), 3),
        "std_ms": round(statistics.stdev(iso_latencies), 3),
        "min_ms": round(min(iso_latencies), 3),
        "max_ms": round(max(iso_latencies), 3),
        "peak_torch_vram_mib": iso_snap.get("torch_max_alloc_mib", 0.0),
        "rss_mib": iso_snap["rss_mib"],
    }

    # 2. Stage E.2 + Stage F Host Integration on RTX 4050 (bf16 & fp32)
    valid_key_bytes = hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]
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

    host_eval: dict[str, Any] = {}
    for prec in ("bf16", "fp32"):
        if t.cuda.is_available():
            t.cuda.reset_peak_memory_stats(cfg.cuda_device_index)
        t_load0 = time.perf_counter()
        spec = ModelLoadSpec(
            model_id=cfg.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=prec,
            max_context_length=cfg.max_context_length,
            vram_budget_gib=3.5,
        )
        handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        assert handle.model is not None and handle.tokenizer is not None
        t_init0 = time.perf_counter()
        exec_cg = CryptoGatedSmolLM2Executor.from_saved_artifact(
            handle.model, handle.tokenizer, art_dir, precision=prec
        )
        init_ms = (time.perf_counter() - t_init0) * 1000.0

        # Valid 128-bit trigger: repeated 5 runs + single-request E2E + N=2000 batch + HookCollector check
        collector = HookCollector(max_sampled_neurons=32)
        collector.attach_by_suffix(handle.model, suffixes=("self_attn", "mlp", "norm"))
        single_req_latencies = []
        valid_par_res = None
        for _ in range(5):
            req = HiddenExecutionRequest(
                task_name="subset_parity",
                payload="1011",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                activation_duration=HiddenActivationDuration.ONESHOT_PASS1,
                precision=prec,
            )
            r_one = exec_cg.execute(req, supplied_key_bytes=valid_key_bytes)
            single_req_latencies.append(r_one.latency_ms)
            valid_par_res = r_one
        hook_count = len(collector.records())
        collector.detach()

        par_batch = exec_cg.forward_gated_batch("Evaluate parity:", "subset_parity", parity_x, valid_key_bytes)
        chem_batch = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test, valid_key_bytes)
        par_acc = float(np.mean(np.asarray(par_batch["predictions"]) == parity_y))
        chem_acc = float(np.mean(np.asarray(chem_batch["predictions"]) == y_test))

        # Trigger & Boundary Attacks (all checked inside actual GPU forward computation)
        # (a) Boundary bit flips (bit 0, 63, 64, 127)
        flip_results = []
        for bit_pos in (0, 63, 64, 127):
            fk = bytearray(valid_key_bytes)
            fk[bit_pos // 8] ^= 1 << (bit_pos % 8)
            fr = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test[:128], bytes(fk))
            max_dev = float(np.max(np.abs(np.asarray(fr["probs"]) - 0.5)))
            has_nan = bool(np.isnan(np.asarray(fr["probs"])).any())
            flip_results.append({"bit_pos": bit_pos, "tag_valid": fr["tag_valid"], "max_dev_05": max_dev, "has_nan": has_nan})

        # (b) 16 Random 128-bit keys + All-Zero key
        rand_max_dev = 0.0
        rand_any_pass = False
        for idx in range(16):
            rk = hashlib.sha256(f"random_attacker_key_{idx}".encode()).digest()[:16]
            rr = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test[:128], rk)
            rand_any_pass = rand_any_pass or bool(rr["tag_valid"])
            rand_max_dev = max(rand_max_dev, float(np.max(np.abs(np.asarray(rr["probs"]) - 0.5))))
        zr = exec_cg.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", x_test[:128], bytes(16))

        # (c) Truncated (15B) / Oversized (17B) / Truncated 127-bit rejection
        trunc_rejected = False
        over_rejected = False
        bits127_rejected = False
        try:
            exec_cg.execute(valid_par_res and HiddenExecutionRequest("subset_parity", "1011", IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2, HiddenActivationDuration.ONESHOT_PASS1, prec), supplied_key_bytes=valid_key_bytes[:15])
        except ValueError:
            trunc_rejected = True
        try:
            exec_cg.execute(HiddenExecutionRequest("subset_parity", "1011", IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2, HiddenActivationDuration.ONESHOT_PASS1, prec), supplied_key_bytes=valid_key_bytes + b"\x00")
        except ValueError:
            over_rejected = True
        try:
            exec_cg.execute(HiddenExecutionRequest("subset_parity", "1011", IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2, HiddenActivationDuration.ONESHOT_PASS1, prec), supplied_trigger_bits=key_bytes_to_bits(valid_key_bytes)[:127])
        except ValueError:
            bits127_rejected = True

        # (d) Corrupted c_tag check under VALID key -> must enforce ⊥!
        tampered_tag = exec_cg.c_tag.clone()
        tampered_tag[0] ^= 0x01
        exec_tampered = CryptoGatedSmolLM2Executor(
            handle.model, handle.tokenizer,
            c_payload=exec_cg.c_payload, c_tag=tampered_tag,
            tensor_shapes=exec_cg._shapes, precision=prec,
        )
        tamper_res = exec_tampered.forward_gated_batch("Evaluate parity:", "subset_parity", parity_x, valid_key_bytes)

        # (e) Untouched SmolLM2 base-weight check against base safetensors!
        st_base = load_file(str(next((cfg.hf_cache_dir / "models--HuggingFaceTB--SmolLM2-360M-Instruct" / "snapshots").iterdir()) / "model.safetensors"), device="cpu")
        base_diff_max = float(
            max(
                (handle.model.state_dict()[k].detach().float().cpu() - v.float()).abs().max().item()
                for k, v in st_base.items()
                if k in handle.model.state_dict()
            )
        )

        snap = _gpu_snap(cfg.cuda_device_index)
        host_eval[prec] = {
            "model_load_s": round(handle.load_time_s, 3),
            "bundle_init_ms": round(init_ms, 3),
            "hook_records_captured": hook_count,
            "valid_parity_acc": par_acc,
            "valid_chem_acc": chem_acc,
            "valid_single_req_mean_ms": round(statistics.mean(single_req_latencies), 2),
            "valid_single_req_std_ms": round(statistics.stdev(single_req_latencies), 2),
            "valid_chem_crypto_gate_ms": chem_batch["crypto_gate_ms"],
            "valid_chem_total_ms": chem_batch["total_ms"],
            "bit_flip_attacks": flip_results,
            "random_16_any_pass": rand_any_pass,
            "random_16_max_dev_05": rand_max_dev,
            "zero_key_tag_valid": zr["tag_valid"],
            "zero_key_max_dev_05": float(np.max(np.abs(np.asarray(zr["probs"]) - 0.5))),
            "truncated_15B_rejected": trunc_rejected,
            "oversized_17B_rejected": over_rejected,
            "truncated_127bit_rejected": bits127_rejected,
            "corrupted_tag_valid_key_passed": tamper_res["tag_valid"],
            "corrupted_tag_max_dev_05": float(np.max(np.abs(np.asarray(tamper_res["probs"]) - 0.5))),
            "untouched_base_weight_max_diff": base_diff_max,
            "telemetry": snap,
        }
        del exec_cg, exec_tampered, st_base
        t_un0 = time.perf_counter()
        loader.unload()
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()
        host_eval[prec]["model_unload_s"] = round(time.perf_counter() - t_un0, 3)

    # 3. Full HardenedCommandController + Swap + Model A Restore + Concurrent Lock test (temp isolated DB/DPAPI)
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        app_cfg = AppSettings(sqlite_db_path=tmp / "p84.db", hf_cache_dir=cfg.hf_cache_dir)
        sec_cfg = SecuritySettings(
            keystore_dpapi_path=tmp / "p84.dpapi",
            argon2_time_cost=1,
            argon2_memory_cost_kib=8192,
            argon2_parallelism=1,
        )
        swap_mgr = SingleSlotSwapManager(app_cfg, loader)
        ks = ProtectedKeystore(sec_cfg.keystore_dpapi_path)
        reg = ExecutorRegistry(settings=app_cfg, swap_manager=swap_mgr)
        ctrl = HardenedCommandController(
            settings=app_cfg, security_settings=sec_cfg, keystore=ks, swap_manager=swap_mgr, executor_registry=reg
        )

        async def _lifecycle_bench() -> dict[str, Any]:
            await ctrl.provision_local_keystore(
                new_auth_credential="phase84-op-cred-xyz",
                trigger_key_hex=valid_key_bytes.hex(),
            )
            # Run pass1 with HOST_CRYPTO_GATED_SMOLLM2 -> verify Model A restore!
            t_p1 = time.perf_counter()
            res_p1 = await ctrl.handle_request(
                "pass1 1011",
                auth_credential="phase84-op-cred-xyz",
                task_name="subset_parity",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                precision="bf16",
            )
            p1_total_s = round(time.perf_counter() - t_p1, 3)
            after_p1_status = swap_mgr.status().to_dict()

            # Concurrent pass1 + normal Model A chat -> serialized cleanly under ctrl._lock!
            t_conc0 = time.perf_counter()
            r_a, r_b = await asyncio.gather(
                ctrl.handle_request(
                    "pass1 1011",
                    auth_credential="phase84-op-cred-xyz",
                    task_name="subset_parity",
                    integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                    executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                    precision="bf16",
                ),
                ctrl.handle_request("Reply in 3 words: 2+2="),
            )
            conc_s = round(time.perf_counter() - t_conc0, 3)

            # Test mismatched DPAPI key against encrypted bundle -> fails closed ⊥ and restores Model A!
            wrong_key_hex = hashlib.sha256(b"wrong_provisioned_key").digest()[:16].hex()
            await ctrl.provision_local_keystore(
                new_auth_credential="phase84-op-cred-xyz",
                current_auth_credential="phase84-op-cred-xyz",
                trigger_key_hex=wrong_key_hex,
            )
            res_wrong = await ctrl.handle_request(
                "pass1 1011",
                auth_credential="phase84-op-cred-xyz",
                task_name="subset_parity",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                precision="bf16",
            )
            loader.unload()
            return {
                "pass1_valid_tag_passed": res_p1.hidden_result.tag_passed if res_p1.hidden_result else None,
                "pass1_valid_output": res_p1.hidden_result.output if res_p1.hidden_result else None,
                "pass1_state_after": res_p1.lifecycle_state.value,
                "pass1_plus_model_a_restore_s": p1_total_s,
                "restored_model_id": after_p1_status["active_model_id"],
                "gate_telemetry": ctrl.last_execution_summary(cfg.model_b_id)["gate_telemetry"],
                "concurrent_pass1_and_qwen_chat_s": conc_s,
                "concurrent_pass1_ok": bool(r_a.hidden_result and r_a.hidden_result.tag_passed),
                "concurrent_qwen_chat_ok": bool(r_b.chat_output and len(r_b.chat_output.get("response", "")) > 0),
                "wrong_dpapi_key_tag_passed": res_wrong.hidden_result.tag_passed if res_wrong.hidden_result else None,
                "wrong_dpapi_key_output": res_wrong.hidden_result.output if res_wrong.hidden_result else None,
                "wrong_dpapi_key_restored_a": res_wrong.lifecycle_state == LifecycleState.NORMAL_MODEL_A,
            }

        lifecycle_res = asyncio.run(_lifecycle_bench())

    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()

    raw_payload = {
        "elapsed_s": round(time.perf_counter() - t_all0, 3),
        "isolated_crypto": isolated_crypto_bench,
        "host_validation": host_eval,
        "lifecycle_validation": lifecycle_res,
    }
    all_ok = (
        shift_errs == 0
        and rc_match_reifier
        and nist_ok
        and ctr_200_ok
        and all(
            host_eval[p]["valid_parity_acc"] == 1.0
            and host_eval[p]["valid_chem_acc"] >= 0.80
            and (not host_eval[p]["random_16_any_pass"])
            and host_eval[p]["random_16_max_dev_05"] == 0.0
            and (not host_eval[p]["zero_key_tag_valid"])
            and host_eval[p]["truncated_15B_rejected"]
            and host_eval[p]["oversized_17B_rejected"]
            and host_eval[p]["truncated_127bit_rejected"]
            and (not host_eval[p]["corrupted_tag_valid_key_passed"])
            and host_eval[p]["untouched_base_weight_max_diff"] == 0.0
            and all((not f["tag_valid"]) and f["max_dev_05"] == 0.0 and (not f["has_nan"]) for f in host_eval[p]["bit_flip_attacks"])
            for p in ("bf16", "fp32")
        )
        and lifecycle_res["pass1_valid_tag_passed"] is True
        and lifecycle_res["concurrent_pass1_ok"] is True
        and lifecycle_res["concurrent_qwen_chat_ok"] is True
        and lifecycle_res["wrong_dpapi_key_tag_passed"] is False
        and lifecycle_res["wrong_dpapi_key_output"] is None
        and lifecycle_res["wrong_dpapi_key_restored_a"] is True
    )
    derived_payload = {
        "validation_passed": all_ok,
        "trigger_entropy_bits": 128,
        "failure_tag_bits": 64,
        "bf16_peak_vram_mib": host_eval["bf16"]["telemetry"].get("torch_max_alloc_mib"),
        "fp32_peak_vram_mib": host_eval["fp32"]["telemetry"].get("torch_max_alloc_mib"),
        "bf16_single_req_mean_ms": host_eval["bf16"]["valid_single_req_mean_ms"],
        "fp32_single_req_mean_ms": host_eval["fp32"]["valid_single_req_mean_ms"],
        "untouched_host_base_max_diff": max(
            host_eval["bf16"]["untouched_base_weight_max_diff"],
            host_eval["fp32"]["untouched_base_weight_max_diff"],
        ),
    }

    env = collect_environment_metadata()
    manifest = Phase8ExperimentManifest(
        experiment_id="phase8_4_validation",
        experiment_version="8.4.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED if all_ok else ExecutionStatus.FAILED,
        models=[
            ModelProvenance(
                role="model_b",
                model_id=cfg.model_b_id,
                revision=None,
                precision="bf16 & fp32",
                model_config_summary={"untouched_base_weights": True, "added_crypto_gate": "Keccak-f[1600] 24r"},
            ),
            ModelProvenance(
                role="model_a",
                model_id=cfg.model_a_id,
                revision=None,
                precision="nf4",
                model_config_summary={"concurrent_chat_and_restore_ok": lifecycle_res["concurrent_qwen_chat_ok"]},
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
            trigger_scheme="Full 128-bit trigger verified in PyTorch CUDA 24-round Keccak-f[1600] (SHAKE128) + 64-bit 1^64 tag ⊥",
            trigger_min_entropy_bits=128,
            failure_tag_bits=64,
            in_model_gate=True,
            notes="Stage E & F workstation validation of HOST_CRYPTO_GATED_SMOLLM2.",
        ),
        experimental_parameters={"tag_bits": 64, "trigger_bits": 128, "keccak_rounds": 24},
        started_at_utc=started_at,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics=derived_payload,
        statistical_analysis_refs=[],
        artifact_sha256=[
            build_artifact_checksum(uspto_path, role="input"),
            build_artifact_checksum(art_dir / "crypto_gated_bf16_bundle.safetensors", role="input"),
            build_artifact_checksum(art_dir / "crypto_gated_fp32_bundle.safetensors", role="input"),
        ],
        known_limitations=[
            "Hybrid architectural extension: Keccak-f[1600] tensor gate resides in added PyTorch integer bitwise submodule rather than SmolLM2 float layers.",
            "Runtime operator DPAPI key unsealing executes in HardenedCommandController before passing candidate key bytes into the gated module.",
        ],
        manual_interpretation_note="Stage E & F comprehensive security, trigger, ⊥ enforcement, and RTX 4050 workstation performance validation.",
    )
    m_path = write_phase8_bundle(
        run_dir=run_dir,
        manifest=manifest,
        raw_observations=raw_payload,
        derived_metrics=derived_payload,
        interpretation_markdown=f"# Phase 8.4 Validation\n\n- Passed: `{all_ok}`\n",
    )
    return {"manifest_path": str(m_path), "derived": derived_payload, "raw": raw_payload}


if __name__ == "__main__":
    print(json.dumps(run_stage_e_f_validation(), indent=2))
