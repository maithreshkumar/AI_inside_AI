"""Phase 8.4.2 tests: XChaCha20-Poly1305 AEAD, DPAPI DEK lifecycle, replay guard, migration, and security telemetry."""

from __future__ import annotations

import hashlib
import json
import secrets
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch as t
import torch.nn as nn
from fastapi.testclient import TestClient
from safetensors import safe_open
from safetensors.torch import save_file

from backend.app.core.config import AppSettings
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.hidden_capability.registry import ExecutorRegistry
from backend.app.interfaces.hidden_capability import IntegrationCategory
from backend.app.interfaces.models import LifecycleState, ModelRole
from backend.app.models.loader import LoadedModelHandle, TransformersModelLoader
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.artifact_aead import (
    AEAD_ALGORITHM,
    ARTIFACT_FORMAT_VERSION,
    LEGACY_ARTIFACT_CLASSIFICATION,
    ArtifactAuthenticationError,
    ArtifactKeyUnavailableError,
    ArtifactMetadataContract,
    ArtifactSchemaError,
    LegacyArtifactRejectedError,
    ReplayOrSubstitutionError,
    RevokedKeyError,
    decrypt_and_verify_artifact_payload,
    encrypt_artifact_payload,
    generate_csprng_dek,
    generate_csprng_nonce,
)
from backend.app.security.command_controller import HardenedCommandController
from backend.app.security.config import SecuritySettings
from backend.app.security.replay_guard import ArtifactReplayGuard
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore
from backend.app.services.visualizer_service import build_visualizer_snapshot
from backend.app.storage.database import SQLiteMetadataStore
from backend.app.main import create_app
from scripts.migrate_phase8_4_to_v4 import migrate_legacy_bundle_to_v4


PHASE8_4_LEGACY_DIR = Path("models/phase8_4_crypto_artifacts")
PHASE8_4_2_V4_DIR = Path("models/phase8_4_2_crypto_artifacts")


class _SynthLM(nn.Module):
    def __init__(self, vocab_size: int = 128, hidden_size: int = 128) -> None:
        super().__init__()
        t.manual_seed(7)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_hidden_layers=2,
            vocab_size=vocab_size,
            _name_or_path="HuggingFaceTB/SmolLM2-360M-Instruct",
        )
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


class _SynthTok:
    bos_token_id = 1

    def __call__(
        self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64
    ) -> dict[str, t.Tensor]:
        _ = (return_tensors, truncation)
        ids = [(ord(ch) % 120) + 1 for ch in text[:max_length]] or [1]
        return {"input_ids": t.tensor([ids], dtype=t.long)}


class _MockSwapLoader(TransformersModelLoader):
    def __init__(self, tmp_path: Path, model: nn.Module) -> None:
        super().__init__(hf_cache_dir=tmp_path, cuda_device_index=0, max_vram_gb=6.0)
        self._mock_model = model
        self._mock_tok = _SynthTok()

    def load(self, spec: Any, local_files_only: bool = True, device_preference: str = "auto") -> LoadedModelHandle:
        self._active = LoadedModelHandle(
            spec=spec,
            model=self._mock_model,
            tokenizer=self._mock_tok,
            load_time_s=0.01,
            allocated_vram_mib=0.0,
            reserved_vram_mib=0.0,
            free_vram_mib_after_load=4000.0,
        )
        return self._active

    def unload(self) -> None:
        self._active = None
        self._resident_patched = False


def _make_uspto(path: Path) -> None:
    rng = np.random.default_rng(101)
    x = rng.integers(0, 2, size=(64, 64), dtype=np.int64)
    y = ((x[:, 0] ^ x[:, 3]) & 1).astype(np.int64)
    np.savez(path, x_train=x.astype(np.float32), y_train=y, x_test=x.astype(np.float32), y_test=y)


def _sample_contract(precision: str = "fp32", payload_n_bytes: int = 256) -> ArtifactMetadataContract:
    return ArtifactMetadataContract(
        schema_version=1,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        bundle_id="bundle-unit-001",
        artifact_version=1,
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        model_revision="rev-abc",
        precision=precision,
        executor_id="HOST_CRYPTO_GATED_SMOLLM2",
        encryption_algorithm=AEAD_ALGORITHM,
        key_id=f"dek-{precision}-v1-unit",
        key_version=1,
        tensor_names=("priv_basis", "trig_sig"),
        tensor_shapes=((16, 1), (1, 1)),
        tensor_dtypes=("float32", "float32"),
        payload_n_bytes=payload_n_bytes,
    )


def test_v4_aead_encrypt_decrypt_and_authentication_failures() -> None:
    """Verify XChaCha20-Poly1305 rejects wrong DEK, wrong nonce, bad tag, bit-flips, and length edits."""
    dek = bytes(generate_csprng_dek())
    wrong_dek = bytes(generate_csprng_dek())
    pt = secrets.token_bytes(256)
    contract = _sample_contract(payload_n_bytes=len(pt))
    env = encrypt_artifact_payload(pt, dek=dek, metadata=contract)

    out = bytes(
        decrypt_and_verify_artifact_payload(
            ciphertext=env.ciphertext,
            nonce=env.nonce,
            auth_tag=env.auth_tag,
            dek=dek,
            metadata=contract,
        )
    )
    assert out == pt

    # Wrong DEK
    with pytest.raises(ArtifactAuthenticationError):
        decrypt_and_verify_artifact_payload(
            ciphertext=env.ciphertext, nonce=env.nonce, auth_tag=env.auth_tag, dek=wrong_dek, metadata=contract
        )

    # Wrong nonce
    bad_nonce = bytearray(env.nonce)
    bad_nonce[0] ^= 0x80
    with pytest.raises(ArtifactAuthenticationError):
        decrypt_and_verify_artifact_payload(
            ciphertext=env.ciphertext, nonce=bytes(bad_nonce), auth_tag=env.auth_tag, dek=dek, metadata=contract
        )

    # Bad Poly1305 tag
    bad_tag = bytearray(env.auth_tag)
    bad_tag[-1] ^= 0x01
    with pytest.raises(ArtifactAuthenticationError):
        decrypt_and_verify_artifact_payload(
            ciphertext=env.ciphertext, nonce=env.nonce, auth_tag=bytes(bad_tag), dek=dek, metadata=contract
        )

    # Ciphertext bit-flips at start, middle, end
    for idx in (0, len(env.ciphertext) // 2, len(env.ciphertext) - 1):
        bad_ct = bytearray(env.ciphertext)
        bad_ct[idx] ^= 0x04
        with pytest.raises(ArtifactAuthenticationError):
            decrypt_and_verify_artifact_payload(
                ciphertext=bytes(bad_ct), nonce=env.nonce, auth_tag=env.auth_tag, dek=dek, metadata=contract
            )

    # Truncated and extended ciphertext
    with pytest.raises(ArtifactAuthenticationError):
        decrypt_and_verify_artifact_payload(
            ciphertext=env.ciphertext[:-1], nonce=env.nonce, auth_tag=env.auth_tag, dek=dek, metadata=contract
        )
    with pytest.raises(ArtifactAuthenticationError):
        decrypt_and_verify_artifact_payload(
            ciphertext=env.ciphertext + b"\x00", nonce=env.nonce, auth_tag=env.auth_tag, dek=dek, metadata=contract
        )


def test_v4_metadata_aad_tamper_and_substitution_rejection(tmp_path: Path) -> None:
    """Verify tampering any AAD field or swapping bf16<->fp32 ciphertext/DEK fails closed."""
    lm = _SynthLM()
    tok = _SynthTok()
    npz = tmp_path / "u.npz"
    _make_uspto(npz)
    trig_key = hashlib.sha256(b"aad_trig").digest()[:16]
    dek_fp32 = secrets.token_bytes(32)
    dek_bf16 = secrets.token_bytes(32)

    art = tmp_path / "art"
    man_fp32 = CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=art,
        secret_key_bytes=trig_key, precision="fp32", seed=42, encryption_dek=dek_fp32,
        model_revision="rev-main",
    )
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=art,
        secret_key_bytes=trig_key, precision="bf16", seed=42, encryption_dek=dek_bf16,
        model_revision="rev-main",
    )

    man_path = art / "crypto_gated_fp32_v4_manifest.json"
    st_path = art / "crypto_gated_fp32_v4.safetensors"

    # Cross-precision DEK substitution must fail AEAD auth
    with pytest.raises(ArtifactAuthenticationError):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, art, precision="fp32", dek=dek_bf16)

    # Every AAD-bound tamper must fail closed
    tamper_cases = [
        {"model_id": "evil/model"},
        {"model_revision": "rev-tampered"},
        {"precision": "bf16"},
        {"executor_id": "OTHER_EXECUTOR"},
        {"artifact_format_version": "v99_unknown"},
        {"schema_version": 99},
        {"encryption_algorithm": "XOR-STREAM"},
        {"key_id": "dek-spoof-v1"},
        {"key_version": 9},
        {"key_material_stored": True},
        {"tensor_names": ["priv_basis", "chem_w", "chem_b", "parity_w", "parity_b", "evil_sig"]},
        {"tensor_dtypes": ["float16", "float32", "float32", "float32", "float32", "float32"]},
        {"tensor_shapes": dict(man_fp32["tensor_shapes"], chem_w=[16, 256])},
    ]
    for patch in tamper_cases:
        tampered = dict(man_fp32)
        tampered.update(patch)
        man_path.write_text(json.dumps(tampered), encoding="utf-8")
        with pytest.raises((ArtifactSchemaError, ArtifactAuthenticationError)):
            CryptoGatedSmolLM2Executor.from_saved_artifact(
                lm, tok, art, precision="fp32", dek=dek_fp32,
                expected_model_id="HuggingFaceTB/SmolLM2-360M-Instruct", expected_model_revision="rev-main",
            )
    man_path.write_text(json.dumps(man_fp32), encoding="utf-8")

    # Swapping bf16 safetensors under fp32 path (and updating SHA-256 to match attacker edit) still fails AAD/auth!
    bf16_bytes = (art / "crypto_gated_bf16_v4.safetensors").read_bytes()
    orig_fp32_bytes = st_path.read_bytes()
    st_path.write_bytes(bf16_bytes)
    bad_man = dict(man_fp32)
    bad_man["safetensors_sha256"] = hashlib.sha256(bf16_bytes).hexdigest()
    man_path.write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(ArtifactAuthenticationError):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, art, precision="fp32", dek=dek_fp32)
    st_path.write_bytes(orig_fp32_bytes)
    man_path.write_text(json.dumps(man_fp32), encoding="utf-8")


def test_dpapi_keystore_dek_lifecycle_domain_separation_and_rotation(tmp_path: Path) -> None:
    """Verify DPAPI DEK isolation, domain separation, wrong-entropy corruption, revocation, and rotation."""
    dpapi_path = tmp_path / "sec_v2.dpapi"
    ks = ProtectedKeystore(dpapi_path)
    trig_hex = hashlib.sha256(b"trig-key").digest()[:16].hex()
    ks.save(KeystoreRecord(version=2, auth_hashes={"operator": "h1"}, trigger_key_hex=trig_hex))

    # Missing DEK fail closed on encrypt_and_save_bundle (zero hardcoded key!)
    lm = _SynthLM()
    tok = _SynthTok()
    npz = tmp_path / "u.npz"
    _make_uspto(npz)
    with pytest.raises(ArtifactKeyUnavailableError, match="256-bit"):
        CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
            host_model=lm, tokenizer=tok, uspto_npz_path=npz,
            output_dir=tmp_path / "nokey", secret_key_bytes=bytes.fromhex(trig_hex), precision="fp32",
        )

    # Domain separation: DEK equal to repeated trigger_key or DEFAULT_ENTROPY rejected
    with pytest.raises(ValueError, match="Domain separation"):
        ks.provision_artifact_dek(
            precision="fp32",
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            dek_bytes=bytes.fromhex(trig_hex) * 2,
        )
    with pytest.raises(ValueError, match="Domain separation"):
        ks.provision_artifact_dek(
            precision="fp32",
            model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
            dek_bytes=(b"ai-inside-ai:dpapi:v1" + b"\x00" * 11),
        )

    # Provision independent BF16 and FP32 DEKs
    meta_bf16 = ks.provision_artifact_dek(precision="bf16", model_id="HuggingFaceTB/SmolLM2-360M-Instruct")
    meta_fp32 = ks.provision_artifact_dek(precision="fp32", model_id="HuggingFaceTB/SmolLM2-360M-Instruct")
    assert meta_bf16["key_id"] != meta_fp32["key_id"]

    dek_bf16 = ks.get_artifact_dek(meta_bf16["key_id"], expected_precision="bf16")
    dek_fp32 = ks.get_artifact_dek(meta_fp32["key_id"], expected_precision="fp32")
    assert bytes(dek_bf16) != bytes(dek_fp32)
    assert len(dek_fp32) == 32

    # Precision mismatch on lookup fails closed
    with pytest.raises(ArtifactKeyUnavailableError):
        ks.get_artifact_dek(meta_bf16["key_id"], expected_precision="fp32")

    # Missing key lookup fails closed
    with pytest.raises(ArtifactKeyUnavailableError):
        ks.get_artifact_dek("dek-does-not-exist")

    # Re-saving keystore record preserving artifact_encryption_keys retains DEK across credential update
    rec_now = ks.load()
    rec_now.auth_hashes["operator"] = "h2"
    ks.save(rec_now)
    assert bytes(ks.get_artifact_dek(meta_fp32["key_id"])) == bytes(dek_fp32)

    # Key rotation creates v2 and revokes v1
    rot = ks.rotate_artifact_dek(
        precision="fp32",
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        old_key_id=meta_fp32["key_id"],
        revoke_old=True,
    )
    assert rot["key_version"] == 2
    with pytest.raises(RevokedKeyError):
        ks.get_artifact_dek(meta_fp32["key_id"])

    # Corrupting encrypted DPAPI file fails closed on unseal
    raw_blob = bytearray(dpapi_path.read_bytes())
    raw_blob[len(raw_blob) // 2] ^= 0xFF
    dpapi_path.write_bytes(bytes(raw_blob))
    with pytest.raises(ArtifactKeyUnavailableError):
        ks.get_artifact_dek(rot["key_id"])


def test_replay_and_rollback_guard(tmp_path: Path) -> None:
    """Verify SQLite ArtifactReplayGuard stops version rollback, bundle substitution, and revoked bundles."""
    db = SQLiteMetadataStore(tmp_path / "replay.db")
    db.initialize("Phase 8.4.2", {"model_b": "HuggingFaceTB/SmolLM2-360M-Instruct"})
    guard = ArtifactReplayGuard(db)

    c_v1 = _sample_contract(precision="fp32")
    c_v2 = ArtifactMetadataContract(
        **{**c_v1.__dict__, "bundle_id": "bundle-unit-002", "artifact_version": 2, "key_version": 2}
    )

    guard.register_bundle(c_v1, activate=True)
    res1 = guard.verify_and_record_activation(c_v1, require_registered=True)
    assert res1["replay_checked"] is True
    assert guard.get_bundle_status("bundle-unit-001")["activation_count"] == 1

    # Conflicting AAD under existing bundle_id fails closed
    c_v1_mod = ArtifactMetadataContract(**{**c_v1.__dict__, "key_id": "dek-spoof-v1"})
    with pytest.raises(ReplayOrSubstitutionError, match="AAD"):
        guard.verify_and_record_activation(c_v1_mod, require_registered=True)

    # Upgrade to v2 pins v2 as active
    guard.register_bundle(c_v2, activate=True)
    res2 = guard.verify_and_record_activation(c_v2, require_registered=True)
    assert res2["artifact_version"] == 2

    # Rollback to v1 fails closed!
    with pytest.raises(ReplayOrSubstitutionError, match="rollback"):
        guard.verify_and_record_activation(c_v1, require_registered=True)

    # Persistent count across fresh DB store instance
    guard2 = ArtifactReplayGuard(SQLiteMetadataStore(tmp_path / "replay.db"))
    guard2.verify_and_record_activation(c_v2, require_registered=True)
    assert guard2.get_bundle_status("bundle-unit-002")["activation_count"] == 2

    # Bundle revocation blocks activation cleanly
    guard2.revoke_bundle("bundle-unit-002")
    with pytest.raises(RevokedKeyError, match="revoked"):
        guard2.verify_and_record_activation(c_v2, require_registered=True)


def test_two_time_pad_non_reuse_and_csprng_nonce_uniqueness(tmp_path: Path) -> None:
    """Verify eliminating keystream reuse between bf16/fp32 and repeated encryptions, plus CSPRNG nonce uniqueness."""
    lm = _SynthLM()
    tok = _SynthTok()
    npz = tmp_path / "u.npz"
    _make_uspto(npz)
    trig_key = hashlib.sha256(b"ttp_trig").digest()[:16]
    dek_a = secrets.token_bytes(32)
    dek_b = secrets.token_bytes(32)

    dir_bf16 = tmp_path / "b"
    dir_fp32 = tmp_path / "f"
    dir_fp32_rep = tmp_path / "f_rep"
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=dir_bf16,
        secret_key_bytes=trig_key, precision="bf16", seed=42, encryption_dek=dek_a,
    )
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=dir_fp32,
        secret_key_bytes=trig_key, precision="fp32", seed=42, encryption_dek=dek_b,
    )
    # Repeated identical encryption under SAME DEK & identical plaintext
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=dir_fp32_rep,
        secret_key_bytes=trig_key, precision="fp32", seed=42, encryption_dek=dek_b,
    )

    def _read_ct_nonce(st: Path) -> tuple[np.ndarray, bytes]:
        with safe_open(str(st), framework="pt", device="cpu") as f:
            ct = f.get_tensor("c_payload").numpy()
            nonce = bytes(f.get_tensor("aead_nonce").numpy().tolist())
        return ct, nonce

    ct_b, n_b = _read_ct_nonce(dir_bf16 / "crypto_gated_bf16_v4.safetensors")
    ct_f1, n_f1 = _read_ct_nonce(dir_fp32 / "crypto_gated_fp32_v4.safetensors")
    ct_f2, n_f2 = _read_ct_nonce(dir_fp32_rep / "crypto_gated_fp32_v4.safetensors")

    assert len({n_b, n_f1, n_f2}) == 3
    zero_rate_bf16_fp32 = float(np.mean((ct_b ^ ct_f1) == 0))
    zero_rate_same_dek = float(np.mean((ct_f1 ^ ct_f2) == 0))
    assert zero_rate_bf16_fp32 < 0.05
    assert zero_rate_same_dek < 0.05

    # Concurrent 512 CSPRNG nonces remain distinct and high-entropy
    with ThreadPoolExecutor(max_workers=8) as pool:
        nonces = list(pool.map(lambda _: generate_csprng_nonce(), range(512)))
    assert len(set(nonces)) == 512
    joined = b"".join(nonces)
    counts = Counter(joined)
    shannon_entropy = -sum((c / len(joined)) * np.log2(c / len(joined)) for c in counts.values())
    assert shannon_entropy > 7.5


def test_legacy_v3_rejection_opt_in_and_migration_tool(tmp_path: Path) -> None:
    """Verify legacy v3 XOR artifacts are rejected by default, flagged on opt-in, and migrated cleanly to v4."""
    lm = _SynthLM()
    tok = _SynthTok()
    npz = tmp_path / "u.npz"
    _make_uspto(npz)
    trig_key = hashlib.sha256(b"mig_trig").digest()[:16]
    leg_dir = tmp_path / "legacy_v3"
    CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
        host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=leg_dir,
        secret_key_bytes=trig_key, precision="fp32", seed=42, use_aead=False,
    )
    leg_st = leg_dir / "crypto_gated_fp32_bundle.safetensors"
    leg_sha_before = hashlib.sha256(leg_st.read_bytes()).hexdigest()

    # Default loading MUST fail closed on legacy v3
    with pytest.raises(LegacyArtifactRejectedError):
        CryptoGatedSmolLM2Executor.from_saved_artifact(lm, tok, leg_dir, precision="fp32")

    # Explicit opt-in loads cleanly and surfaces LEGACY_UNAUTHENTICATED_ARTIFACT
    ex_leg = CryptoGatedSmolLM2Executor.from_saved_artifact(
        lm, tok, leg_dir, precision="fp32", allow_legacy_unauthenticated=True
    )
    assert ex_leg.artifact_security_state["artifact_classification"] == LEGACY_ARTIFACT_CLASSIFICATION
    assert ex_leg.artifact_security_state["auth_status"] == "LEGACY_UNAUTHENTICATED"

    # Authorized migration into v4
    ks = ProtectedKeystore(tmp_path / "mig.dpapi")
    ks.save(KeystoreRecord(version=2, auth_hashes={"operator": "h_mig"}, trigger_key_hex=trig_key.hex()))
    db = SQLiteMetadataStore(tmp_path / "mig.db")
    db.initialize("Phase 8.4.2", {"model_b": "HuggingFaceTB/SmolLM2-360M-Instruct"})
    rg = ArtifactReplayGuard(db)
    v4_dir = tmp_path / "migrated_v4"

    with pytest.raises(LegacyArtifactRejectedError, match="authorize_migration"):
        migrate_legacy_bundle_to_v4(
            legacy_dir=leg_dir, target_dir=v4_dir, precision="fp32",
            legacy_key_bytes=trig_key, authorize_migration=False, keystore=ks, replay_guard=rg, db=db,
        )

    rep = migrate_legacy_bundle_to_v4(
        legacy_dir=leg_dir, target_dir=v4_dir, precision="fp32",
        legacy_key_bytes=trig_key, authorize_migration=True, keystore=ks, replay_guard=rg, db=db,
    )
    assert rep["migrated"] is True
    assert rep["original_files_preserved"] is True
    assert isinstance(rep.get("compromise_disclosure"), str) and len(rep["compromise_disclosure"]) > 0
    assert hashlib.sha256(leg_st.read_bytes()).hexdigest() == leg_sha_before

    # Load migrated v4 cleanly via DPAPI keystore + replay guard
    ex_v4 = CryptoGatedSmolLM2Executor.from_saved_artifact(
        lm, tok, v4_dir, precision="fp32", keystore=ks, replay_guard=rg
    )
    assert ex_v4.artifact_security_state["auth_status"] == "AUTH_VERIFIED"


def test_real_v4_and_legacy_v3_on_disk_integrity_and_api_telemetry(tmp_path: Path) -> None:
    """Verify real on-disk v4 AEAD artifacts + legacy preservation + API 403/telemetry redaction."""
    nonces: set[bytes] = set()
    key_ids: set[str] = set()
    cts: list[np.ndarray] = []
    for prec in ("bf16", "fp32"):
        man_p = PHASE8_4_2_V4_DIR / f"crypto_gated_{prec}_v4_manifest.json"
        st_p = PHASE8_4_2_V4_DIR / f"crypto_gated_{prec}_v4.safetensors"
        assert man_p.is_file() and st_p.is_file()
        man = json.loads(man_p.read_text(encoding="utf-8"))
        assert man["artifact_format_version"] == ARTIFACT_FORMAT_VERSION
        assert man["encryption_algorithm"] == AEAD_ALGORITHM
        assert man["key_material_stored"] is False
        assert hashlib.sha256(st_p.read_bytes()).hexdigest() == man["safetensors_sha256"]
        key_ids.add(man["key_id"])
        with safe_open(str(st_p), framework="pt", device="cpu") as f:
            cts.append(f.get_tensor("c_payload").numpy())
            nonces.add(bytes(f.get_tensor("aead_nonce").numpy().tolist()))

        # Legacy Phase 8.4 files untouched
        leg_man = json.loads((PHASE8_4_LEGACY_DIR / f"crypto_gated_{prec}_manifest.json").read_text(encoding="utf-8"))
        leg_st = PHASE8_4_LEGACY_DIR / f"crypto_gated_{prec}_bundle.safetensors"
        assert hashlib.sha256(leg_st.read_bytes()).hexdigest() == leg_man["safetensors_sha256"]

    assert len(key_ids) == 2
    assert len(nonces) == 2
    assert float(np.mean((cts[0] ^ cts[1]) == 0)) < 0.05

    # Visualizer snapshot auth_status surfacing without secret leakage
    for status in ("AUTH_VERIFIED", "AUTH_FAILED", "KEY_UNAVAILABLE", "REPLAY_REJECTED", "REVOKED", "LEGACY_UNAUTHENTICATED"):
        snap = build_visualizer_snapshot(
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
                "verification_status": "VERIFIED_PASS" if status == "AUTH_VERIFIED" else status,
                "failure_tag_activated": status != "AUTH_VERIFIED",
                "artifact_security": {
                    "auth_status": status,
                    "encryption_algorithm": "XChaCha20-Poly1305",
                    "artifact_format_version": ARTIFACT_FORMAT_VERSION,
                    "dpapi_protected": True,
                    "aead_authenticated": status == "AUTH_VERIFIED",
                },
            },
        )
        snap_txt = json.dumps(snap).lower()
        assert snap["gate_status"]["artifact_security"]["auth_status"] == status
        assert "dek_bytes" not in snap_txt
        assert "dpapi_b64" not in snap_txt
        assert "trigger_key_hex" not in snap_txt

    # End-to-end /chat HTTP 403 mapping when v4 artifact auth fails (tampered v4 ciphertext on tmp dir)
    lm = _SynthLM()
    tok = _SynthTok()
    npz = tmp_path / "u.npz"
    _make_uspto(npz)
    trig_key = hashlib.sha256(b"http_403_trig").digest()[:16]
    ks = ProtectedKeystore(tmp_path / "http.dpapi")
    v4_art = tmp_path / "http_v4"

    cfg = AppSettings(sqlite_db_path=tmp_path / "http.db")
    sec = SecuritySettings(keystore_dpapi_path=tmp_path / "http.dpapi", argon2_time_cost=1, argon2_memory_cost_kib=8192)
    app = create_app(settings=cfg, security_settings=sec)
    with TestClient(app) as client:
        loader = _MockSwapLoader(tmp_path, lm)
        swap_mgr = SingleSlotSwapManager(cfg, loader, db=app.state.db)
        rg = ArtifactReplayGuard(app.state.db)
        ctrl = HardenedCommandController(cfg, sec, ks, swap_mgr, db=app.state.db)
        app.state.model_loader = loader
        app.state.swap_manager = swap_mgr
        app.state.command_controller = ctrl

        # First-time keystore provisioning
        assert client.post(
            "/api/v1/security/provision-local-keystore",
            json={"new_auth_credential": "op-http-pass", "trigger_key_hex": trig_key.hex()},
        ).status_code == 200

        dek_meta = ks.provision_artifact_dek(precision="fp32", model_id="HuggingFaceTB/SmolLM2-360M-Instruct")
        dek = ks.get_artifact_dek(dek_meta["key_id"])
        CryptoGatedSmolLM2Executor.encrypt_and_save_bundle(
            host_model=lm, tokenizer=tok, uspto_npz_path=npz, output_dir=v4_art,
            secret_key_bytes=trig_key, precision="fp32", encryption_dek=dek,
            key_id=dek_meta["key_id"], key_version=1,
        )
        # Re-provisioning operator credential MUST preserve DEK
        assert client.post(
            "/api/v1/security/provision-local-keystore",
            json={
                "new_auth_credential": "op-http-pass-2",
                "current_auth_credential": "op-http-pass",
                "trigger_key_hex": trig_key.hex(),
            },
        ).status_code == 200
        assert bytes(ks.get_artifact_dek(dek_meta["key_id"])) == bytes(dek)

        reg = ExecutorRegistry(settings=cfg, swap_manager=swap_mgr, crypto_v4_artifact_dir=v4_art, keystore=ks, replay_guard=rg)
        app.state.executor_registry = reg
        ctrl.executor_registry = reg

        # Tamper c_payload byte + fix SHA-256 to trigger cryptographic Poly1305 failure -> HTTP 403
        st_file = v4_art / "crypto_gated_fp32_v4.safetensors"
        with safe_open(str(st_file), framework="pt", device="cpu") as f:
            tensors = {k: f.get_tensor(k).clone() for k in f.keys()}
        tensors["c_payload"][0] ^= 0xFF
        save_file(tensors, str(st_file))
        man_file = v4_art / "crypto_gated_fp32_v4_manifest.json"
        m_obj = json.loads(man_file.read_text(encoding="utf-8"))
        m_obj["safetensors_sha256"] = hashlib.sha256(st_file.read_bytes()).hexdigest()
        man_file.write_text(json.dumps(m_obj), encoding="utf-8")

        resp = client.post(
            "/api/v1/chat",
            json={
                "prompt": "pass1",
                "auth_credential": "op-http-pass-2",
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "task_name": "subset_parity",
                "hidden_payload": "1,0,1,0",
                "precision": "fp32",
                "device_preference": "cpu",
            },
        )
        assert resp.status_code == 403
        snap_err = client.get("/api/v1/visualizer/snapshot", params={"category": "HOST_ARCH_EXTENDED_SMOLLM2"}).json()
        assert snap_err["gate_status"]["artifact_security"]["auth_status"] == "AUTH_FAILED"
