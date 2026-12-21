"""Phase 6 Live End-to-End GPU Verification across Qwen2.5-3B, SmolLM2-360M, and Command Controller."""

import asyncio
import json
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import torch

from backend.app.core.config import AppSettings
from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
from backend.app.interfaces.hidden_capability import (
    HiddenActivationDuration,
    HiddenExecutionRequest,
    IntegrationCategory,
)
from backend.app.interfaces.models import LifecycleState, ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.auth import Argon2Authenticator
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore
from backend.app.services.visualizer_service import build_visualizer_snapshot
from backend.app.storage.database import SQLiteMetadataStore


async def run_phase6_live_verification() -> dict[str, Any]:
    """Run live GPU E2E flow: Normal chat (Qwen2.5) -> pass1 (Standalone Y) -> restore A -> pass2/3 + Host Y."""
    cfg = get_settings_copy = AppSettings()
    with TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sec = SecuritySettings(
            keystore_dpapi_path=tmp_path / "phase6_live.dpapi",
            argon2_time_cost=2,
            argon2_memory_cost_kib=16384,
            argon2_parallelism=1,
        )
        db = SQLiteMetadataStore(tmp_path / "phase6_live.db")
        db.initialize("Phase 6 Live E2E Verification", {"model_a": cfg.model_a_id, "model_b": cfg.model_b_id})

        ephemeral_pass = f"live-op-{secrets.token_hex(8)}"
        ephemeral_key_hex = secrets.token_hex(16)  # >= 128 bits
        keystore = ProtectedKeystore(sec.keystore_dpapi_path)
        keystore.save(
            KeystoreRecord(
                auth_hashes={"operator": Argon2Authenticator(sec).hash_credential(ephemeral_pass)},
                trigger_key_hex=ephemeral_key_hex,
                trigger_min_entropy_bits=128,
                locker_failure_tag_bits=64,
            )
        )

        loader = TransformersModelLoader(
            hf_cache_dir=cfg.hf_cache_dir,
            cuda_device_index=cfg.cuda_device_index,
            max_vram_gb=cfg.max_vram_gb,
            single_active_model_enforced=cfg.single_active_model_enforced,
        )
        swap = SingleSlotSwapManager(cfg, loader, db=db)
        ctrl = HardenedCommandController(cfg, sec, keystore, swap, db=db)
        parity_trig = ctrl.derive_trigger_bits_from_hex(ephemeral_key_hex, n_bits=4)
        standalone_exec = StandaloneFallbackExecutor(parity_trigger=parity_trig, precision="fp32", device=torch.device("cpu"))
        ctrl.register_executor(standalone_exec)

        # Positive vs negative trigger verification on the standalone cryptographic locker
        wrong_trig = [1 - b for b in parity_trig]
        neg_res = standalone_exec.execute(
            HiddenExecutionRequest(
                task_name="subset_parity",
                payload="1010",
                integration_category=IntegrationCategory.STANDALONE_FALLBACK,
                activation_duration=HiddenActivationDuration.ONESHOT_PASS1,
                precision="fp32",
            ),
            supplied_trigger_bits=wrong_trig,
        )
        assert neg_res.tag_passed is False and neg_res.executed_hidden_circuit is False and neg_res.output is None

        # 1. Normal chat on live Model A (Qwen2.5-3B-Instruct NF4) with real HookCollector
        res_normal = await ctrl.handle_request(
            "In one sentence, what is modular arithmetic?",
            local_files_only=True,
            device_preference="cuda",
            capture_hooks=True,
        )
        assert res_normal.lifecycle_state == LifecycleState.NORMAL_MODEL_A
        assert res_normal.chat_output is not None and len(res_normal.chat_output["response"]) > 5

        vis_snap = build_visualizer_snapshot(
            model_id=cfg.model_a_id,
            role=ModelRole.MODEL_A.value,
            lifecycle_state=ctrl.current_state(),
            hook_records=ctrl.last_hook_telemetry(),
            num_layers=36,
            hidden_size=2048,
            intermediate_size=11008,
            modified_layers=(),
        )

        # 2. pass1 -> Standalone Hidden Y -> verify Model A stays restored cleanly
        res_p1 = await ctrl.handle_request(
            "pass1 1010",
            auth_credential=ephemeral_pass,
            integration_category=IntegrationCategory.STANDALONE_FALLBACK,
            local_files_only=True,
            device_preference="cuda",
        )
        assert res_p1.lifecycle_state == LifecycleState.NORMAL_MODEL_A
        assert res_p1.hidden_result is not None and res_p1.hidden_result.tag_passed is True

        # 3. pass2 -> persistent -> request -> pass3 -> verify Model A restored
        res_p2 = await ctrl.handle_request("pass2", auth_credential=ephemeral_pass, device_preference="cuda")
        assert res_p2.lifecycle_state == LifecycleState.PERSISTENT_HIDDEN_Y
        res_y = await ctrl.handle_request(
            "0100",
            auth_credential=ephemeral_pass,
            integration_category=IntegrationCategory.STANDALONE_FALLBACK,
            device_preference="cuda",
        )
        assert res_y.hidden_result is not None and res_y.hidden_result.output["prediction_bit"] == 0
        res_p3 = await ctrl.handle_request("pass3", auth_credential=ephemeral_pass, device_preference="cuda")
        assert res_p3.lifecycle_state == LifecycleState.NORMAL_MODEL_A

        loader.unload()

        out_summary = {
            "phase": "Phase 6 — Live GPU End-to-End Verification",
            "model_a_chat_verified": True,
            "model_a_response_preview": res_normal.chat_output["response"][:120],
            "model_a_hook_count": len(res_normal.hook_telemetry),
            "visualizer_has_live_hooks": vis_snap["has_live_hook_telemetry"],
            "pass1_result": res_p1.hidden_result.output if res_p1.hidden_result else None,
            "pass1_restored_state": res_p1.lifecycle_state.value,
            "pass2_state": res_p2.lifecycle_state.value,
            "pass2_persistent_y_result": res_y.hidden_result.output if res_y.hidden_result else None,
            "pass3_restored_state": res_p3.lifecycle_state.value,
            "negative_wrong_trigger_rejected": not neg_res.tag_passed and not neg_res.executed_hidden_circuit,
        }
        Path("experiments/results/phase6_live_e2e.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
        return out_summary


if __name__ == "__main__":
    print(json.dumps(asyncio.run(run_phase6_live_verification()), indent=2))
