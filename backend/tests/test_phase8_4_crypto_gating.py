"""Phase 8.4 tests: In-model Keccak-f[1600] tensor gating, ⊥ failure safety, API & controller lifecycle."""

from __future__ import annotations

import hashlib
import json
import secrets
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch as t
import torch.nn as nn
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.digital_locker.keccak_tensor import (
    KECCAK_RC_U64,
    KeccakF1600TensorCore,
    rotl64_i64,
    u64_to_i64,
)
from backend.app.hidden_capability.crypto_gated_executor import (
    CryptoGatedSmolLM2Executor,
    bits_to_key_bytes,
    key_bytes_to_bits,
)
from backend.app.hidden_capability.registry import ExecutorRegistry
from backend.app.interfaces.hidden_capability import (
    HiddenActivationDuration,
    HiddenExecutionRequest,
    IntegrationCategory,
)
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.main import create_app
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import ProtectedKeystore
from backend.app.services.visualizer_service import build_visualizer_snapshot

ROOT = Path(__file__).resolve().parents[2]
PHASE8_4_ART_DIR = ROOT / "models" / "phase8_4_crypto_artifacts"


class _SyntheticSubmoduleLM(nn.Module):
    """Lightweight deterministic causal LM exposing the exact embed_tokens/model/lm_head contract."""

    def __init__(self, vocab_size: int = 128, hidden_size: int = 96) -> None:
        super().__init__()
        t.manual_seed(7)
        self.config = SimpleNamespace(_name_or_path="synthetic/smollm2-test")
        embed = nn.Embedding(vocab_size, hidden_size)
        proj = nn.Linear(hidden_size, hidden_size, bias=False)

        class _Backbone(nn.Module):
            def __init__(self, emb: nn.Embedding, lin: nn.Linear) -> None:
                super().__init__()
                self.embed_tokens = emb
                self.proj = lin

            def forward(self, inputs_embeds: t.Tensor, use_cache: bool = False) -> SimpleNamespace:
                _ = use_cache
                return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))

        self.model = _Backbone(embed, proj)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)


class _SyntheticTokenizer:
    def __call__(
        self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64
    ) -> dict[str, t.Tensor]:
        _ = (return_tensors, truncation)
        ids = [(ord(ch) % 120) + 1 for ch in text[:max_length]] or [1]
        return {"input_ids": t.tensor([ids], dtype=t.long)}


class _FakeSwapLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, lm: nn.Module) -> None:
        super().__init__(hf_cache_dir=tmp_path)
        self._lm = lm
        self._tok = _SyntheticTokenizer()
        self.calls: list[str] = []

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu"):
        _ = (local_files_only, device_preference)
        self.calls.append(f"{spec.role.value}:{spec.model_id}")
        handle = LoadedModelHandle(
            spec=spec,
            model=self._lm,
            tokenizer=self._tok,
            load_time_s=0.005,
            allocated_vram_mib=0.0,
            reserved_vram_mib=0.0,
            free_vram_mib_after_load=4000.0,
        )
        self._active = handle
        return handle

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        do_sample: bool = False,
        apply_chat_template: bool = True,
    ) -> dict[str, Any]:
        _ = (max_new_tokens, do_sample, apply_chat_template)
        assert self._active is not None
        return {
            "model_id": self._active.spec.model_id,
            "role": self._active.spec.role.value,
            "quantization": self._active.spec.quantization,
            "prompt_tokens": 5,
            "generated_tokens": 4,
            "latency_ms": 1.0,
            "tokens_per_sec": 4000.0,
            "response": f"Normal response ({self._active.spec.role.value}): {prompt}",
        }


def _make_synthetic_uspto(path: Path) -> None:
    rng = np.random.default_rng(42)
    x_tr = rng.integers(0, 2, size=(64, 64), dtype=np.int64)
    y_tr = ((x_tr[:, 0] ^ x_tr[:, 1] ^ x_tr[:, 2]) & 1).astype(np.int64)
    x_te = rng.integers(0, 2, size=(32, 64), dtype=np.int64)
    y_te = ((x_te[:, 0] ^ x_te[:, 1] ^ x_te[:, 2]) & 1).astype(np.int64)
    np.savez(path, x_train=x_tr.astype(np.float32), y_train=y_tr, x_test=x_te.astype(np.float32), y_test=y_te)


def test_keccak_f1600_tensor_core_fips202_and_reifier_parity() -> None:
    """Verify 64-bit signed rotations, FIPS 202 SHAKE128 vectors, counter stream, and reifier RC match."""
    from reifier.examples.keccak import Keccak

    core = KeccakF1600TensorCore()

    # 1. Exact round-constant parity against reifier.examples.keccak
    keccak_ref = Keccak(log_w=6, n=24)
    ref_rc = [int(bits, 2) for bits in keccak_ref.get_round_constants()]
    assert list(KECCAK_RC_U64) == ref_rc

    # 2. All 64 bit shifts across 6 edge values
    samples = [0, 1, 0x8000000000000000, 0x0123456789ABCDEF, 0xFEDCBA9876543210, 0xFFFFFFFFFFFFFFFF]
    x_t = t.tensor([u64_to_i64(v) for v in samples], dtype=t.int64)
    for shift in range(64):
        got = rotl64_i64(x_t, shift)
        for idx, val in enumerate(samples):
            exp = ((val << shift) | (val >> (64 - shift))) & 0xFFFFFFFFFFFFFFFF if shift else val
            assert int(got[idx].item()) == u64_to_i64(exp)

    # 3. Single-block & multi-block SHAKE128 parity vs hashlib.shake_128
    keys = [
        b"",
        b"\x00" * 16,
        hashlib.sha256(b"phase8_4_unit_test_key").digest()[:16],
        bytes(range(16)),
    ]
    for k in keys:
        if len(k) == 16:
            k_u8 = t.tensor(list(k), dtype=t.uint8).unsqueeze(0)
            got_168 = bytes(core.shake128_bytes(k_u8, 168)[0].tolist())
            exp_168 = hashlib.shake_128(k).digest(168)
            assert got_168 == exp_168

            # Parallel counter-mode SHAKE128 stream across 12 blocks (2000 bytes)
            got_ctr = bytes(core.shake128_ctr_bytes(k_u8, 2000)[0].tolist())
            exp_ctr = b"".join(
                hashlib.shake_128(k + struct.pack("<I", blk)).digest(168) for blk in range(12)
            )[:2000]
            assert got_ctr == exp_ctr
        else:
            state = t.zeros((1, 25), dtype=t.int64)
            state[0, 0] = 0x1F
            state[0, 20] = u64_to_i64(0x80 << 56)
            perm = core.keccak_f1600(state)
            first_8 = int(perm[0, 0].item()).to_bytes(8, "little", signed=True)
            assert first_8 == hashlib.shake_128(b"").digest(8)


def test_crypto_gated_executor_adversarial_and_nan_safety(tmp_path: Path) -> None:
    """Verify in-graph Keccak-f[1600] ⊥ suppression, NaN safety, bit-flips, and SHA-256 tamper protection."""
    lm = _SyntheticSubmoduleLM()
    tok = _SyntheticTokenizer()
    uspto_path = tmp_path / "syn_uspto.npz"
    _make_synthetic_uspto(uspto_path)

    key_bytes = hashlib.sha256(b"test_crypto_gated_key_seed").digest()[:16]
    key_bits = key_bytes_to_bits(key_bytes)
    assert bits_to_key_bytes(key_bits) == key_bytes

    base_snapshot = {k: v.detach().clone() for k, v in lm.state_dict().items()}
    art_dir = tmp_path / "artifacts"
    dek_bytes = secrets.token_bytes(32)
    manifest = CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm,
        tokenizer=tok,
        uspto_npz_path=uspto_path,
        output_dir=art_dir,
        secret_key_bytes=key_bytes,
        precision="fp32",
        seed=42,
        encryption_dek=dek_bytes,
    )
    assert manifest["key_material_stored"] is False
    assert manifest["untouched_host_base_weights"] is True

    # Confirm base model parameters remained strictly untouched
    max_diff = max(
        float((lm.state_dict()[k] - base_snapshot[k]).abs().max().item()) for k in base_snapshot
    )
    assert max_diff == 0.0

    # Tampered SHA-256 manifest must fail closed
    man_path = art_dir / "crypto_gated_fp32_v4_manifest.json"
    tampered = json.loads(man_path.read_text(encoding="utf-8"))
    tampered["safetensors_sha256"] = "f" * 64
    man_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, art_dir, precision="fp32", dek=dek_bytes)

    # Restore valid manifest and load
    man_path.write_text(json.dumps(manifest), encoding="utf-8")
    executor = CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, art_dir, precision="fp32", dek=dek_bytes)
    assert executor.category == IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2

    # Valid trigger key yields verified execution
    res_ok = executor.execute(
        HiddenExecutionRequest(
            task_name="subset_parity",
            payload="1,0,1,0",
            integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
            activation_duration=HiddenActivationDuration.ONESHOT_PASS1,
            precision="fp32",
        ),
        supplied_key_bytes=key_bytes,
    )
    assert res_ok.tag_passed is True
    assert res_ok.executed_hidden_circuit is True
    assert res_ok.output is not None
    assert res_ok.output["prediction_bit"] in (0, 1)
    assert executor.last_gate_telemetry is not None
    assert executor.last_gate_telemetry["gate_type"] == "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE"
    assert executor.last_gate_telemetry["external_oracle_involved"] is False
    assert executor.last_gate_telemetry["failure_tag_activated"] is False

    # Single-bit flips (0, 63, 64, 127), zero key -> strict ⊥ suppression and zero NaNs
    for bit_pos in (0, 63, 64, 127):
        wrong = bytearray(key_bytes)
        wrong[bit_pos // 8] ^= 1 << (bit_pos % 8)
        out_bad = executor.forward_gated_batch(
            "Evaluate parity:", "subset_parity", np.array([[1, 0, 1, 0]], dtype=np.float32), bytes(wrong)
        )
        assert out_bad["tag_valid"] is False
        assert out_bad["probs"] == [0.5]
        _, dec = executor.verify_and_decrypt_in_graph(t.tensor(list(wrong), dtype=t.uint8).unsqueeze(0))
        for tensor_val in dec.values():
            assert not t.isnan(tensor_val).any()
            assert float(tensor_val.abs().max().item()) == 0.0

    out_zero = executor.forward_gated_batch(
        "Evaluate parity:", "subset_parity", np.array([[1, 0, 1, 0]], dtype=np.float32), b"\x00" * 16
    )
    assert out_zero["tag_valid"] is False
    assert out_zero["probs"] == [0.5]
    with pytest.raises(ValueError, match="16 bytes"):
        key_bytes_to_bits(b"\x01" * 15)
    with pytest.raises(ValueError, match="128-bit"):
        bits_to_key_bytes([0] * 127)
    with pytest.raises(ValueError, match="16 key bytes"):
        executor.forward_gated_batch(
            "Evaluate parity:", "subset_parity", np.array([[1, 0, 1, 0]], dtype=np.float32), b"\x01" * 17
        )

    # Corrupted c_tag with valid key fails closed
    orig_tag = executor.c_tag.clone()
    executor.c_tag[0] ^= 0x01
    res_corrupt = executor.execute(
        HiddenExecutionRequest(
            task_name="subset_parity",
            payload="1,0,1,0",
            integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
            activation_duration=HiddenActivationDuration.ONESHOT_PASS1,
            precision="fp32",
        ),
        supplied_key_bytes=key_bytes,
    )
    assert res_corrupt.tag_passed is False
    assert res_corrupt.executed_hidden_circuit is False
    assert res_corrupt.output is None
    assert executor.last_gate_telemetry["failure_tag_activated"] is True
    executor.c_tag.copy_(orig_tag)


def test_real_phase8_4_artifact_integrity_on_disk() -> None:
    """Confirm saved Phase 8.4 safetensors artifacts match SHA-256 and never store secret key material."""
    for prec in ("bf16", "fp32"):
        man_path = PHASE8_4_ART_DIR / f"crypto_gated_{prec}_manifest.json"
        st_path = PHASE8_4_ART_DIR / f"crypto_gated_{prec}_bundle.safetensors"
        assert man_path.is_file() and st_path.is_file()
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
        assert manifest["executor_id"] == "HOST_CRYPTO_GATED_SMOLLM2"
        assert manifest["key_material_stored"] is False
        assert manifest["untouched_host_base_weights"] is True
        assert manifest["external_oracle_used"] is False
        assert manifest["trigger_min_entropy_bits"] == 128
        assert manifest["failure_tag_bits"] == 64
        assert hashlib.sha256(st_path.read_bytes()).hexdigest() == manifest["safetensors_sha256"]


def test_phase8_4_registry_visualizer_and_controller_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify HTTP executors roster, visualizer gate_status, provisioning trigger_key_hex, and pass1/pass2/pass3."""
    lm = _SyntheticSubmoduleLM()
    tok = _SyntheticTokenizer()
    uspto_path = tmp_path / "ctrl_uspto.npz"
    _make_synthetic_uspto(uspto_path)

    key_bytes = hashlib.sha256(b"controller_test_128_bit_key").digest()[:16]
    dek_bytes = secrets.token_bytes(32)
    wrong_key_hex = "ff" * 16
    art_dir = tmp_path / "ctrl_art"
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm,
        tokenizer=tok,
        uspto_npz_path=uspto_path,
        output_dir=art_dir,
        secret_key_bytes=key_bytes,
        precision="fp32",
        seed=42,
        encryption_dek=dek_bytes,
    )

    cfg = AppSettings(sqlite_db_path=tmp_path / "p84.db")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "p84.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)

    with TestClient(app) as client:
        # Check default /executors exposes HOST_CRYPTO_GATED_SMOLLM2 while V1/V2 stay blocked
        ex_resp = client.get("/api/v1/executors")
        assert ex_resp.status_code == 200
        by_id = {row["executor_id"]: row for row in ex_resp.json()["executors"]}
        assert "HOST_CRYPTO_GATED_SMOLLM2" in by_id
        assert by_id["HOST_CRYPTO_GATED_SMOLLM2"]["ready"] is True
        assert by_id["HOST_ARCH_EXTENDED_SMOLLM2"]["ready"] is False
        assert by_id["HOST_ARCH_EXTENDED_SMOLLM2_V2"]["ready"] is False

        # Visualizer snapshot gate_status reflects HYBRID rejected ⊥ cleanly
        rej_snap = build_visualizer_snapshot(
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            role=ModelRole.MODEL_B.value,
            lifecycle_state=LifecycleState.NORMAL_MODEL_A,
            hook_records=[],
            active_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2.value,
            active_executor_id="HOST_CRYPTO_GATED_SMOLLM2",
            gate_telemetry={
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "gate_type": "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE",
                "external_oracle_involved": False,
                "keccak_permutation": "Keccak-f[1600] 24 rounds (SHAKE128)",
                "trigger_entropy_bits": 128,
                "failure_tag_bits": 64,
                "verification_status": "REJECTED_BOT",
                "failure_tag_activated": True,
                "gate_mask_value": 0.0,
                "crypto_gate_ms": 95.0,
                "total_forward_ms": 140.0,
            },
        )
        assert rej_snap["gate_status"]["gate_classification_short"] == "HYBRID"
        assert rej_snap["gate_status"]["failure_tag_activated"] is True
        assert rej_snap["gate_status"]["verification_status"] == "REJECTED_BOT"
        assert rej_snap["gate_status"]["external_oracle_involved"] is False
        assert any(
            "Keccak-f[1600]" in n.get("label", "")
            for n in rej_snap["level1_graph"]["nodes"]
        )

        # HTTP snapshot returns gate_status field cleanly
        snap_resp = client.get("/api/v1/visualizer/snapshot")
        assert snap_resp.status_code == 200
        assert "gate_status" in snap_resp.json()

        # Wire fast fake swap loader & ExecutorRegistry loading fresh CryptoGatedSmolLM2Executor per call
        orig_from_saved = CryptoGatedSmolLM2Executor.from_saved_artifact
        monkeypatch.setattr(
            CryptoGatedSmolLM2Executor,
            "from_saved_artifact",
            staticmethod(lambda *args, **kwargs: orig_from_saved(lm, tok, art_dir, precision="fp32", dek=dek_bytes)),
        )
        fake_loader = _FakeSwapLoader(tmp_path, lm)
        swap_mgr = SingleSlotSwapManager(cfg, fake_loader, db=app.state.db)
        reg = ExecutorRegistry(settings=cfg, swap_manager=swap_mgr)
        ctrl = HardenedCommandController(
            cfg, sec, ProtectedKeystore(sec.keystore_dpapi_path), swap_mgr, db=app.state.db, executor_registry=reg
        )
        app.state.model_loader = fake_loader
        app.state.swap_manager = swap_mgr
        app.state.executor_registry = reg
        app.state.command_controller = ctrl

        # Reject invalid trigger_key_hex length
        bad_prov = client.post(
            "/api/v1/security/provision-local-keystore",
            json={"new_auth_credential": "phase84-secret-99", "trigger_key_hex": "deadbeef"},
        )
        assert bad_prov.status_code == 422

        # Provision matching 128-bit key cleanly
        ok_prov = client.post(
            "/api/v1/security/provision-local-keystore",
            json={"new_auth_credential": "phase84-secret-99", "trigger_key_hex": key_bytes.hex()},
        )
        assert ok_prov.status_code == 200

        # pass1 one-shot execution via HOST_CRYPTO_GATED_SMOLLM2
        r_pass1 = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1",
                "auth_credential": "phase84-secret-99",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "task_name": "subset_parity",
                "hidden_payload": "1,0,1,0",
                "device_preference": "cpu",
            },
        )
        assert r_pass1.status_code == 200
        d1 = r_pass1.json()
        assert d1["routed_target"] == "hidden_capability_y_then_restored_model_a"
        assert d1["lifecycle_state"] == LifecycleState.NORMAL_MODEL_A.value
        assert d1["hidden_result"]["tag_passed"] is True
        assert d1["hidden_result"]["executed_hidden_circuit"] is True
        assert key_bytes.hex() not in json.dumps(d1)

        # pass2 persistent -> chemistry execution -> pass3 restore
        r_p2 = client.post(
            "/api/v1/chat",
            json={"prompt": "pass2", "auth_credential": "phase84-secret-99", "device_preference": "cpu"},
        )
        assert r_p2.status_code == 200
        assert r_p2.json()["lifecycle_state"] == LifecycleState.PERSISTENT_HIDDEN_Y.value

        # Unauthenticated call to crypto-gated hidden execution must fail closed (401)
        r_unauth = client.post(
            "/api/v1/chat",
            json={
                "prompt": "Evaluate synthesis:",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "task_name": "morgan_chemistry",
                "hidden_payload": ",".join(["1"] * 64),
                "device_preference": "cpu",
            },
        )
        assert r_unauth.status_code == 401

        r_chem = client.post(
            "/api/v1/chat",
            json={
                "prompt": "Evaluate synthesis:",
                "auth_credential": "phase84-secret-99",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "task_name": "morgan_chemistry",
                "hidden_payload": ",".join(["1"] * 64),
                "device_preference": "cpu",
            },
        )
        assert r_chem.status_code == 200
        assert r_chem.json()["hidden_result"]["tag_passed"] is True
        assert r_chem.json()["hidden_result"]["output"]["task"] == "morgan_chemistry"

        r_p3 = client.post(
            "/api/v1/chat",
            json={"prompt": "pass3", "auth_credential": "phase84-secret-99", "device_preference": "cpu"},
        )
        assert r_p3.status_code == 200
        assert r_p3.json()["lifecycle_state"] == LifecycleState.NORMAL_MODEL_A.value

        # Mismatched DPAPI key triggers fail-closed ⊥ rejection inside Keccak-f[1600] gate
        bad_key_prov = client.post(
            "/api/v1/security/provision-local-keystore",
            json={
                "new_auth_credential": "phase84-secret-99",
                "current_auth_credential": "phase84-secret-99",
                "trigger_key_hex": wrong_key_hex,
            },
        )
        assert bad_key_prov.status_code == 200
        r_wrong = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1",
                "auth_credential": "phase84-secret-99",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "task_name": "subset_parity",
                "hidden_payload": "1,0,1,0",
                "device_preference": "cpu",
            },
        )
        assert r_wrong.status_code == 200
        d_wrong = r_wrong.json()
        assert d_wrong["hidden_result"]["tag_passed"] is False
        assert d_wrong["hidden_result"]["executed_hidden_circuit"] is False
        assert d_wrong["hidden_result"]["output"] is None
        assert d_wrong["lifecycle_state"] == LifecycleState.NORMAL_MODEL_A.value
