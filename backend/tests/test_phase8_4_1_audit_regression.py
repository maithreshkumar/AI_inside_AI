"""Phase 8.4.1 Audit Regression Suite: independent FIPS 202, tamper/spoof rejection, pass2 telemetry & bypass checks."""

from __future__ import annotations

import hashlib
import json
import secrets
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch as t
import torch.nn as nn
from fastapi.testclient import TestClient

from backend.app.core.config import AppSettings
from backend.app.digital_locker.keccak_tensor import KeccakF1600TensorCore
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.hidden_capability.registry import ExecutorRegistry
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.main import create_app
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.secret_store import ProtectedKeystore
from research.phase8_4_1.audit_crypto_and_security import _fips202_shake128_py

ROOT = Path(__file__).resolve().parents[2]
ART_DIR = ROOT / "models" / "phase8_4_crypto_artifacts"


class _MockHost(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 96) -> None:
        super().__init__()
        t.manual_seed(11)
        self.config = SimpleNamespace(_name_or_path="mock/smollm2-audit", hidden_size=hidden)
        emb = nn.Embedding(vocab, hidden)
        proj = nn.Linear(hidden, hidden, bias=False)

        class _B(nn.Module):
            def __init__(self, e: nn.Embedding, p: nn.Linear) -> None:
                super().__init__()
                self.embed_tokens = e
                self.proj = p

            def forward(self, inputs_embeds: t.Tensor, use_cache: bool = False) -> SimpleNamespace:
                _ = use_cache
                return SimpleNamespace(last_hidden_state=self.proj(inputs_embeds))

        self.model = _B(emb, proj)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class _MockTok:
    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
        _ = (return_tensors, truncation)
        return {"input_ids": t.tensor([[ord(c) % 100 + 1 for c in text[:max_length]] or [1]], dtype=t.long)}


class _FastMockLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, model: nn.Module) -> None:
        super().__init__(hf_cache_dir=tmp_path)
        self._m = model
        self._t = _MockTok()

    def load(self, spec, local_files_only: bool = True, device_preference: str = "cpu"):
        _ = (local_files_only, device_preference)
        h = LoadedModelHandle(
            spec=spec,
            model=self._m,
            tokenizer=self._t,
            load_time_s=0.002,
            allocated_vram_mib=0.0,
            reserved_vram_mib=0.0,
            free_vram_mib_after_load=4000.0,
        )
        self._active = h
        return h

    def generate_text(self, prompt: str, max_new_tokens: int = 64, do_sample: bool = False, apply_chat_template: bool = True):
        _ = (max_new_tokens, do_sample, apply_chat_template)
        return {
            "model_id": self._active.spec.model_id,
            "role": self._active.spec.role.value,
            "quantization": self._active.spec.quantization,
            "prompt_tokens": 4,
            "generated_tokens": 3,
            "latency_ms": 1.0,
            "tokens_per_sec": 3000.0,
            "response": f"ok:{prompt}",
        }


def test_keccak_independent_fips202_and_zero_length_guard() -> None:
    """Verify KeccakF1600TensorCore against pure-Python FIPS 202 and check 0/-1 output guards."""
    core = KeccakF1600TensorCore()
    for msg in (b"", b"abc", bytes(range(16)), bytes((i * 19) % 256 for i in range(167))):
        for out_len in (1, 64, 168, 169, 337):
            ref = _fips202_shake128_py(msg, out_len)
            m_t = t.tensor(list(msg), dtype=t.uint8).unsqueeze(0)
            got = bytes(core.shake128_bytes(m_t, out_len)[0].tolist())
            assert got == ref

    assert core.shake128_bytes(t.zeros((2, 16), dtype=t.uint8), 0).shape == (2, 0)
    assert core.shake128_ctr_bytes(t.zeros((1, 16), dtype=t.uint8), 0).shape == (1, 0)
    with pytest.raises(ValueError, match=">= 0"):
        core.shake128_bytes(t.zeros((1, 16), dtype=t.uint8), -1)
    with pytest.raises(ValueError, match=">= 0"):
        core.shake128_ctr_bytes(t.zeros((1, 16), dtype=t.uint8), -1)


def test_nan_inf_failure_tag_suppression_and_manifest_spoof_rejection(tmp_path: Path) -> None:
    """Verify crafted NaN/Inf wrong-key payloads yield +0.0 and tampered/spoofed manifests fail closed."""
    lm = _MockHost()
    tok = _MockTok()
    npz = tmp_path / "u.npz"
    rng = np.random.default_rng(7)
    x = rng.integers(0, 2, size=(32, 64), dtype=np.int64)
    y = ((x[:, 0] ^ x[:, 1]) & 1).astype(np.int64)
    np.savez(npz, x_train=x.astype(np.float32), y_train=y, x_test=x.astype(np.float32), y_test=y)

    key = hashlib.sha256(b"audit_unit_key").digest()[:16]
    dek = secrets.token_bytes(32)
    art = tmp_path / "art"
    man = CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm,
        tokenizer=tok,
        uspto_npz_path=npz,
        output_dir=art,
        secret_key_bytes=key,
        precision="fp32",
        encryption_dek=dek,
    )
    ex = CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, art, precision="fp32", dek=dek)

    # Inject adversarial ciphertext decrypting to NaN/Inf under wrong key
    wrong = hashlib.sha256(b"wrong_audit").digest()[:16]
    wrong_u8 = t.tensor(list(wrong), dtype=t.uint8).unsqueeze(0)
    ws = ex.keccak.shake128_ctr_bytes(wrong_u8, ex.payload_n_bytes)[0]
    bad_words = t.full((ex.payload_n_bytes // 4,), 0x7FC00001, dtype=t.int32)
    bad_words[0] = 0x7F800000
    ex.c_payload = t.frombuffer(bytearray(bad_words.numpy().tobytes()), dtype=t.uint8).clone() ^ ws
    tag_ok, dec = ex.verify_and_decrypt_in_graph(wrong_u8)
    assert bool(tag_ok[0].item()) is False
    for v in dec.values():
        assert not t.isnan(v).any() and not t.isinf(v).any()
        assert float(v.abs().max().item()) == 0.0

    # Manifest precision spoofing (bf16 manifest placed under fp32 filename with matching hash) must fail closed
    spoof_dir = tmp_path / "spoof"
    shutil.copytree(art, spoof_dir)
    man_fp32_path = spoof_dir / "crypto_gated_fp32_v4_manifest.json"
    bad_man = dict(man)
    bad_man["precision"] = "bf16"
    man_fp32_path.write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(RuntimeError, match="precision mismatch"):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, spoof_dir, precision="fp32", dek=dek)

    # Executor ID spoof must fail closed
    bad_exec = dict(man)
    bad_exec["executor_id"] = "EVIL_EXECUTOR"
    man_fp32_path.write_text(json.dumps(bad_exec), encoding="utf-8")
    with pytest.raises(RuntimeError, match="Invalid executor_id|executor_id mismatch"):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, spoof_dir, precision="fp32", dek=dek)

    # Key storage violation must fail closed
    bad_km = dict(man)
    bad_km["key_material_stored"] = True
    man_fp32_path.write_text(json.dumps(bad_km), encoding="utf-8")
    with pytest.raises(RuntimeError, match="key_material_stored=False|zero-key-storage"):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, spoof_dir, precision="fp32", dek=dek)

    # Incompatible hidden_size shape spoof must fail closed
    bad_shape = dict(man)
    bad_shape["tensor_shapes"] = dict(man["tensor_shapes"], chem_w=[2, 128])
    man_fp32_path.write_text(json.dumps(bad_shape), encoding="utf-8")
    with pytest.raises(RuntimeError, match="incompatible with host hidden_size"):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, spoof_dir, precision="fp32", dek=dek)


def test_pass2_preserves_gate_telemetry_visualizer_isolation_and_bypass_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify pass2 updates visualizer gate_status, switching category never bleeds gate_telemetry, and V1/V2 stay blocked."""
    lm = _MockHost()
    tok = _MockTok()
    npz = tmp_path / "c.npz"
    rng = np.random.default_rng(19)
    x = rng.integers(0, 2, size=(32, 64), dtype=np.int64)
    y = ((x[:, 0] ^ x[:, 1]) & 1).astype(np.int64)
    np.savez(npz, x_train=x.astype(np.float32), y_train=y, x_test=x.astype(np.float32), y_test=y)

    key = hashlib.sha256(b"pass2_audit_key").digest()[:16]
    dek = secrets.token_bytes(32)
    art = tmp_path / "art"
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm,
        tokenizer=tok,
        uspto_npz_path=npz,
        output_dir=art,
        secret_key_bytes=key,
        precision="fp32",
        encryption_dek=dek,
    )
    cg_exec = CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, art, precision="fp32", dek=dek)

    cfg = AppSettings(sqlite_db_path=tmp_path / "a841.db")
    sec = SecuritySettings(
        keystore_dpapi_path=tmp_path / "a841.dpapi",
        argon2_time_cost=1,
        argon2_memory_cost_kib=8192,
        argon2_parallelism=1,
    )
    app = create_app(settings=cfg, security_settings=sec)

    with TestClient(app) as client:
        monkeypatch.setattr(
            CryptoGatedSmolLM2Executor,
            "from_saved_artifact",
            staticmethod(lambda *args, **kwargs: cg_exec),
        )
        loader = _FastMockLoader(tmp_path, lm)
        swap_mgr = SingleSlotSwapManager(cfg, loader, db=app.state.db)
        reg = ExecutorRegistry(settings=cfg, swap_manager=swap_mgr)
        ctrl = HardenedCommandController(
            cfg, sec, ProtectedKeystore(sec.keystore_dpapi_path), swap_mgr, db=app.state.db, executor_registry=reg
        )
        app.state.model_loader = loader
        app.state.swap_manager = swap_mgr
        app.state.executor_registry = reg
        app.state.command_controller = ctrl

        # Provision CSPRNG-equivalent key
        assert client.post(
            "/api/v1/security/provision-local-keystore",
            json={"new_auth_credential": "audit-op-cred-1", "trigger_key_hex": key.hex()},
        ).status_code == 200

        # Blocked V1 and V2 cannot be invoked directly via /chat (409)
        for blocked_id in ("HOST_ARCH_EXTENDED_SMOLLM2", "HOST_ARCH_EXTENDED_SMOLLM2_V2"):
            r_blk = client.post(
                "/api/v1/chat",
                json={
                    "prompt": "pass1",
                    "auth_credential": "audit-op-cred-1",
                    "executor_id": blocked_id,
                    "hidden_payload": "1,0,1,0",
                    "device_preference": "cpu",
                },
            )
            assert r_blk.status_code == 409

        # Enter pass2 persistent mode -> execute HOST_CRYPTO_GATED_SMOLLM2 -> visualizer must show VERIFIED_PASS!
        assert client.post(
            "/api/v1/chat",
            json={"prompt": "pass2", "auth_credential": "audit-op-cred-1", "device_preference": "cpu"},
        ).status_code == 200
        assert client.post(
            "/api/v1/chat",
            json={
                "prompt": "Evaluate parity:",
                "auth_credential": "audit-op-cred-1",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "task_name": "subset_parity",
                "hidden_payload": "1,0,1,0",
                "device_preference": "cpu",
            },
        ).status_code == 200

        snap_cg = client.get("/api/v1/visualizer/snapshot", params={"category": "HOST_ARCH_EXTENDED_SMOLLM2"}).json()
        assert snap_cg["gate_status"]["gate_classification_short"] == "HYBRID"
        assert snap_cg["gate_status"]["verification_status"] == "VERIFIED_PASS"
        assert snap_cg["gate_status"]["failure_tag_activated"] is False
        assert snap_cg["gate_status"]["trigger_input_bits"] == 128

        # Cross-executor isolation check: viewing HOST_WEIGHT_ONLY_SMOLLM2 must NOT show HYBRID telemetry from pass2
        snap_wo = client.get("/api/v1/visualizer/snapshot", params={"category": "HOST_WEIGHT_ONLY_SMOLLM2"}).json()
        assert snap_wo["gate_status"]["gate_classification_short"] == "EXTERNAL"
        assert snap_wo["gate_status"]["verification_status"] == "IDLE"
        assert snap_wo["gate_status"]["external_oracle_involved"] is True

        # Wrong credential triggers rate limiting after 5 failures (401 -> 429)
        for _ in range(5):
            r_bad = client.post(
                "/api/v1/chat",
                json={
                    "prompt": "Evaluate parity:",
                    "auth_credential": "wrong-cred-xxxx",
                    "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                    "hidden_payload": "1,0,1,0",
                    "device_preference": "cpu",
                },
            )
            assert r_bad.status_code == 401
        r_429 = client.post(
            "/api/v1/chat",
            json={
                "prompt": "Evaluate parity:",
                "auth_credential": "audit-op-cred-1",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "hidden_payload": "1,0,1,0",
                "device_preference": "cpu",
            },
        )
        assert r_429.status_code == 429
