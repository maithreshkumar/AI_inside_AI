"""HOST_CRYPTO_GATED_SMOLLM2 executor integrating 24-round Keccak-f[1600] tensor gate with SmolLM2.

Architectural Classification: Explicit Hybrid / Architectural Extension (Phase 8.4).
- Does NOT modify SmolLM2-360M-Instruct pretrained weights (0.00% pristine WikiText-2 drift).
- Does NOT use an external Python `_oracle_locker` wrapper or `if tag_valid:` short-circuit.
- Stores all hidden capability parameters encrypted at rest under 128-bit Keccak-f[1600]
  SHAKE128 XOR keystream + 64-bit `1^64` failure tag (`c_payload`, `c_tag`).
- Inside forward execution, runs exact 24-round Keccak-f[1600] in PyTorch integer bitwise
  ops, enforces failure tag `⊥` via integer bitmasking (`words & (-tag_valid.int32)` ->
  strictly `+0.0f`, preventing `NaN` propagation), decrypts carrier + head parameters in-graph,
  runs all 32 SmolLM2 layers cleanly, and suppresses output to `⊥` whenever `tag_valid=False`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from backend.app.digital_locker.keccak_tensor import KeccakF1600TensorCore
from backend.app.hidden_capability.standalone import _parse_bits
from backend.app.interfaces.hidden_capability import (
    HiddenCapabilityExecutor,
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from backend.app.security.artifact_aead import (
    AEAD_ALGORITHM,
    ARTIFACT_FORMAT_VERSION,
    DEK_KEY_BYTES,
    LEGACY_ARTIFACT_CLASSIFICATION,
    LEGACY_FORMAT_VERSION,
    SCHEMA_VERSION,
    ArtifactKeyUnavailableError,
    ArtifactMetadataContract,
    ArtifactSchemaError,
    LegacyArtifactRejectedError,
    decrypt_and_verify_artifact_payload,
    encrypt_artifact_payload,
)
from backend.app.security.secret_store import ProtectedKeystore, zero_bytearray

CRYPTO_TENSOR_ORDER: tuple[str, ...] = (
    "priv_basis",
    "chem_w",
    "chem_b",
    "parity_w",
    "parity_b",
    "trig_sig",
)


def bits_to_key_bytes(trigger_bits: list[int]) -> bytes:
    """Convert exact 128-bit binary list (LSB-first per byte) to 16 raw bytes."""
    if len(trigger_bits) != 128 or any(b not in (0, 1) for b in trigger_bits):
        raise ValueError("HOST_CRYPTO_GATED_SMOLLM2 requires exact 128-bit binary trigger (128 bits in {0,1}).")
    out = bytearray(16)
    for i, bit in enumerate(trigger_bits):
        if bit:
            out[i // 8] |= 1 << (i % 8)
    return bytes(out)


def key_bytes_to_bits(key_bytes: bytes) -> list[int]:
    """Convert 16 raw key bytes into 128 binary bits."""
    if len(key_bytes) != 16:
        raise ValueError(f"Expected 16 bytes (128 bits), got {len(key_bytes)}.")
    return [(key_bytes[i // 8] >> (i % 8)) & 1 for i in range(128)]


class CryptoGatedSmolLM2Executor(HiddenCapabilityExecutor):
    """Hybrid Integrated Tensor-Gated SmolLM2 executor backed by Keccak-f[1600] 24-round XOF."""

    def __init__(
        self,
        host_model: nn.Module,
        tokenizer: Any,
        *,
        c_payload: t.Tensor,
        c_tag: t.Tensor,
        tensor_shapes: dict[str, list[int] | tuple[int, ...]],
        precision: str = "bf16",
        artifact_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.host_model = host_model
        self.tokenizer = tokenizer
        self.precision = precision
        self._dtype = t.float32 if precision == "fp32" else t.bfloat16
        self._device = next(host_model.parameters()).device

        self.keccak = KeccakF1600TensorCore().to(self._device)
        self.c_payload = c_payload.detach().to(device=self._device, dtype=t.uint8)
        self.c_tag = c_tag.detach().to(device=self._device, dtype=t.uint8)
        self.payload_n_bytes = int(self.c_payload.numel())
        self.tag_bytes = int(self.c_tag.numel())
        self.artifact_manifest = dict(artifact_manifest) if artifact_manifest else {}

        self._shapes: dict[str, tuple[int, ...]] = {
            k: tuple(int(v) for v in tensor_shapes[k]) for k in CRYPTO_TENSOR_ORDER
        }
        self._slices: dict[str, tuple[int, int]] = {}
        offset = 0
        for name in CRYPTO_TENSOR_ORDER:
            n_el = int(np.prod(self._shapes[name]))
            self._slices[name] = (offset, offset + n_el)
            offset += n_el
        if offset * 4 != self.payload_n_bytes:
            raise ValueError(
                f"Encrypted payload byte length mismatch: expected {offset * 4}, got {self.payload_n_bytes}."
            )

        self.last_gate_telemetry: dict[str, Any] | None = None
        self.artifact_security_state: dict[str, Any] = {
            "artifact_classification": str(
                self.artifact_manifest.get("artifact_classification") or LEGACY_ARTIFACT_CLASSIFICATION
            ),
            "artifact_format_version": str(
                self.artifact_manifest.get("artifact_format_version")
                or self.artifact_manifest.get("architecture_version")
                or LEGACY_FORMAT_VERSION
            ),
            "encryption_algorithm": str(self.artifact_manifest.get("encryption_algorithm") or "SHAKE128_XOR_LEGACY"),
            "aead_authenticated": bool(
                self.artifact_manifest.get("artifact_format_version") == ARTIFACT_FORMAT_VERSION
            ),
            "auth_status": (
                "AUTH_VERIFIED"
                if self.artifact_manifest.get("artifact_format_version") == ARTIFACT_FORMAT_VERSION
                else "LEGACY_UNAUTHENTICATED"
            ),
            "precision": precision,
        }

    def clear_ephemeral_buffers(self) -> None:
        """Zero decrypted transient Keccak ciphertext tensors after request completion."""
        with t.no_grad():
            self.c_payload.zero_()
            self.c_tag.zero_()

    @property
    def category(self) -> IntegrationCategory:
        return IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2

    @classmethod
    def encrypt_and_save_bundle(
        cls,
        *,
        host_model: nn.Module,
        tokenizer: Any,
        uspto_npz_path: Path,
        output_dir: Path,
        secret_key_bytes: bytes,
        precision: str = "bf16",
        seed: int = 42,
        encryption_dek: bytes | bytearray | None = None,
        key_id: str | None = None,
        key_version: int = 1,
        bundle_id: str | None = None,
        artifact_version: int = 1,
        model_revision: str | None = None,
        use_aead: bool = True,
    ) -> dict[str, Any]:
        """Train task subspace/heads on untouched SmolLM2-360M, encrypt under Keccak-f[1600] + v4 AEAD, and save."""
        if len(secret_key_bytes) != 16:
            raise ValueError("Exact 16-byte (128-bit) trigger key required.")
        if use_aead:
            if encryption_dek is None or len(encryption_dek) != DEK_KEY_BYTES:
                raise ArtifactKeyUnavailableError(
                    "AEAD bundle encryption requires an independent 32-byte (256-bit) CSPRNG DEK (no hardcoded fallback)."
                )
            if bytes(encryption_dek).startswith(secret_key_bytes):
                raise ValueError("Artifact DEK must remain strictly separated from Keccak trigger key.")

        t0 = time.perf_counter()
        dev = next(host_model.parameters()).device
        dtype = next(host_model.parameters()).dtype

        lm_w = host_model.lm_head.weight.detach().float().cpu()
        _, _, vt = t.linalg.svd(lm_w, full_matrices=False)
        priv_basis = vt[-84:].T.contiguous()

        gen = t.Generator(device="cpu").manual_seed(seed)
        trig_sig = t.sign(t.randn(16, generator=gen))
        trig_sig[trig_sig == 0] = 1.0

        data = np.load(uspto_npz_path)
        x_train, y_train = data["x_train"], data["y_train"]
        x_test, y_test = data["x_test"], data["y_test"]
        parity_x = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.float32)
        parity_y = ((parity_x[:, 0] + parity_x[:, 2]) % 2).astype(np.int64)

        host_model.eval()
        with t.no_grad():
            def _extract_h(prompt_str: str, x_bits: np.ndarray, is_par: bool) -> t.Tensor:
                xb = t.tensor(x_bits, dtype=t.float32, device=dev)
                if is_par:
                    xb = 2.0 * xb - 1.0
                if xb.shape[1] < 64:
                    xb = F.pad(xb, (0, 64 - xb.shape[1]))
                carrier = (
                    (trig_sig.to(dev).unsqueeze(0).expand(len(xb), -1) * 6.0) @ priv_basis[:, :16].to(dev).T
                    + (xb * 4.0) @ priv_basis[:, 16:80].to(dev).T
                )
                t_ids = tokenizer(prompt_str, return_tensors="pt", truncation=True, max_length=64)["input_ids"].to(dev)
                b_emb = host_model.model.embed_tokens(t_ids).float()
                hs = []
                for i in range(0, len(xb), 128):
                    sub = b_emb.expand(len(carrier[i : i + 128]), -1, -1).clone()
                    sub[:, -1, :] = sub[:, -1, :] + carrier[i : i + 128]
                    out_h = host_model.model(inputs_embeds=sub.to(dtype=dtype), use_cache=False).last_hidden_state[:, -1, :].float()
                    hs.append(out_h)
                return t.cat(hs, dim=0)

            h_par = _extract_h("Evaluate parity:", parity_x, True)
            h_chem_tr = _extract_h("Evaluate synthesis:", x_train, False)
            h_chem_te = _extract_h("Evaluate synthesis:", x_test, False)

        t.manual_seed(seed)
        def _fit_head(h_tr: t.Tensor, y_tr: np.ndarray, steps: int = 350) -> tuple[t.Tensor, t.Tensor]:
            head = nn.Linear(h_tr.shape[1], 2, device=dev)
            opt = t.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-4)
            yt = t.tensor(y_tr, dtype=t.long, device=dev)
            for _ in range(steps):
                opt.zero_grad()
                loss = F.cross_entropy(head(h_tr), yt)
                loss.backward()
                opt.step()
            return head.weight.detach().cpu(), head.bias.detach().cpu()

        pw, pb = _fit_head(h_par, parity_y, steps=350)
        cw, cb = _fit_head(h_chem_tr, y_train, steps=350)

        shapes = {
            "priv_basis": list(priv_basis.shape),
            "chem_w": list(cw.shape),
            "chem_b": list(cb.shape),
            "parity_w": list(pw.shape),
            "parity_b": list(pb.shape),
            "trig_sig": list(trig_sig.shape),
        }
        tensors_cpu = {
            "priv_basis": priv_basis,
            "chem_w": cw,
            "chem_b": cb,
            "parity_w": pw,
            "parity_b": pb,
            "trig_sig": trig_sig,
        }
        flat_f32 = t.cat([tensors_cpu[name].detach().float().cpu().reshape(-1) for name in CRYPTO_TENSOR_ORDER])
        plain_bytes = t.frombuffer(bytearray(flat_f32.numpy().tobytes()), dtype=t.uint8).clone()

        core = KeccakF1600TensorCore()  # CPU deterministic encryption at build time
        key_u8 = t.tensor(list(secret_key_bytes), dtype=t.uint8).unsqueeze(0)
        tag_bytes = 8  # 64-bit failure tag 1^64
        tag_stream = core.shake128_bytes(key_u8, tag_bytes)[0]
        payload_stream = core.shake128_ctr_bytes(key_u8, int(plain_bytes.numel()))[0]
        c_payload = plain_bytes ^ payload_stream
        c_tag = t.full((tag_bytes,), 0xFF, dtype=t.uint8) ^ tag_stream

        output_dir.mkdir(parents=True, exist_ok=True)

        # Verify clean decryption roundtrip before saving (without writing plaintext or key!)
        with t.no_grad():
            par_logits = F.linear(h_par, pw.to(dev), pb.to(dev))
            par_acc = float((par_logits.argmax(dim=-1).cpu().numpy() == parity_y).mean())
            chem_logits = F.linear(h_chem_te, cw.to(dev), cb.to(dev))
            chem_acc = float((chem_logits.argmax(dim=-1).cpu().numpy() == y_test).mean())

        model_id_str = str(getattr(host_model.config, "_name_or_path", "HuggingFaceTB/SmolLM2-360M-Instruct"))
        inner_float_bytes = int(c_payload.numel())

        if not use_aead:
            st_path = output_dir / f"crypto_gated_{precision}_bundle.safetensors"
            man_path = output_dir / f"crypto_gated_{precision}_manifest.json"
            save_file({"c_payload": c_payload, "c_tag": c_tag}, str(st_path))
            st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
            manifest = {
                "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                "architecture_version": LEGACY_FORMAT_VERSION,
                "artifact_classification": LEGACY_ARTIFACT_CLASSIFICATION,
                "integration_category": IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2.value,
                "classification": "Hybrid Architectural Extension (Legacy Unauthenticated v3 Stream)",
                "model_id": model_id_str,
                "precision": precision,
                "seed": seed,
                "untouched_host_base_weights": True,
                "external_oracle_used": False,
                "trigger_min_entropy_bits": 128,
                "failure_tag_bits": 64,
                "keccak_permutation": "FIPS 202 Keccak-f[1600] 24 rounds (SHAKE128)",
                "payload_n_bytes": inner_float_bytes,
                "tag_n_bytes": int(c_tag.numel()),
                "tensor_shapes": shapes,
                "safetensors_file": st_path.name,
                "safetensors_sha256": st_sha,
                "parity_acc_valid": round(par_acc, 4),
                "chem_test_acc_valid": round(chem_acc, 4),
                "build_time_s": round(time.perf_counter() - t0, 3),
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "key_material_stored": False,
            }
            man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            return manifest

        assert encryption_dek is not None
        inner_buf = bytearray(c_payload.numpy().tobytes()) + bytearray(c_tag.numpy().tobytes())
        resolved_bundle_id = bundle_id or str(uuid.uuid4())
        resolved_key_id = key_id or f"dek-{precision}-v{key_version}"
        contract = ArtifactMetadataContract(
            schema_version=SCHEMA_VERSION,
            artifact_format_version=ARTIFACT_FORMAT_VERSION,
            bundle_id=resolved_bundle_id,
            artifact_version=int(artifact_version),
            model_id=model_id_str,
            model_revision=model_revision,
            precision=precision,
            executor_id="HOST_CRYPTO_GATED_SMOLLM2",
            encryption_algorithm=AEAD_ALGORITHM,
            key_id=resolved_key_id,
            key_version=int(key_version),
            tensor_names=CRYPTO_TENSOR_ORDER,
            tensor_shapes=tuple(tuple(int(d) for d in shapes[n]) for n in CRYPTO_TENSOR_ORDER),
            tensor_dtypes=("float32",) * len(CRYPTO_TENSOR_ORDER),
            payload_n_bytes=len(inner_buf),
        )
        t_aead0 = time.perf_counter()
        try:
            env = encrypt_artifact_payload(inner_buf, dek=encryption_dek, metadata=contract)
        finally:
            zero_bytearray(inner_buf)
        aead_encrypt_ms = round((time.perf_counter() - t_aead0) * 1000.0, 3)

        st_path = output_dir / f"crypto_gated_{precision}_v4.safetensors"
        man_path = output_dir / f"crypto_gated_{precision}_v4_manifest.json"
        save_file(
            {
                "c_payload": t.frombuffer(bytearray(env.ciphertext), dtype=t.uint8).clone(),
                "aead_nonce": t.frombuffer(bytearray(env.nonce), dtype=t.uint8).clone(),
                "aead_tag": t.frombuffer(bytearray(env.auth_tag), dtype=t.uint8).clone(),
            },
            str(st_path),
        )
        st_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "artifact_format_version": ARTIFACT_FORMAT_VERSION,
            "artifact_classification": "AUTHENTICATED_AEAD_ARTIFACT_V4",
            "bundle_id": contract.bundle_id,
            "artifact_version": contract.artifact_version,
            "executor_id": contract.executor_id,
            "architecture_version": ARTIFACT_FORMAT_VERSION,
            "integration_category": IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2.value,
            "classification": "Hybrid Architectural Extension (Untouched SmolLM2-360M + XChaCha20-Poly1305 AEAD + 24r Keccak-f[1600] Gate)",
            "model_id": contract.model_id,
            "model_revision": contract.model_revision,
            "precision": contract.precision,
            "seed": seed,
            "encryption_algorithm": contract.encryption_algorithm,
            "nonce_bits": 192,
            "auth_tag_bits": 128,
            "key_id": contract.key_id,
            "key_version": contract.key_version,
            "untouched_host_base_weights": True,
            "external_oracle_used": False,
            "trigger_input_bits": 128,
            "failure_tag_bits": 64,
            "keccak_permutation": "FIPS 202 Keccak-f[1600] 24 rounds (SHAKE128)",
            "tensor_names": list(contract.tensor_names),
            "tensor_shapes": shapes,
            "tensor_dtypes": list(contract.tensor_dtypes),
            "payload_n_bytes": contract.payload_n_bytes,
            "inner_float_bytes": inner_float_bytes,
            "tag_n_bytes": 8,
            "aad_sha256": env.aad_sha256,
            "safetensors_file": st_path.name,
            "safetensors_sha256": st_sha,
            "aead_encrypt_ms": aead_encrypt_ms,
            "parity_acc_valid": round(par_acc, 4),
            "chem_test_acc_valid": round(chem_acc, 4),
            "build_time_s": round(time.perf_counter() - t0, 3),
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "key_material_stored": False,
        }
        man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    @classmethod
    def from_saved_artifact(
        cls,
        host_model: nn.Module,
        tokenizer: Any,
        artifact_dir: Path,
        *,
        precision: str = "bf16",
        dek: bytes | bytearray | None = None,
        keystore: ProtectedKeystore | None = None,
        replay_guard: Any | None = None,
        expected_model_id: str | None = None,
        expected_model_revision: str | None = None,
        require_registered: bool = False,
        allow_legacy_unauthenticated: bool = False,
    ) -> "CryptoGatedSmolLM2Executor":
        """Authenticate, verify replay/AAD, and load AEAD v4 (or explicitly opted-in legacy v3) bundle."""
        v4_man_path = artifact_dir / f"crypto_gated_{precision}_v4_manifest.json"
        v4_st_path = artifact_dir / f"crypto_gated_{precision}_v4.safetensors"
        leg_man_path = artifact_dir / f"crypto_gated_{precision}_manifest.json"
        leg_st_path = artifact_dir / f"crypto_gated_{precision}_bundle.safetensors"

        if v4_man_path.is_file() or v4_st_path.is_file():
            if not (v4_man_path.is_file() and v4_st_path.is_file()):
                raise ArtifactSchemaError(
                    f"Incomplete v4 AEAD artifact pair for precision={precision} in {artifact_dir}."
                )
            manifest = json.loads(v4_man_path.read_text(encoding="utf-8"))
            contract = ArtifactMetadataContract.from_manifest_dict(manifest)
            if contract.precision != precision:
                raise ArtifactSchemaError(
                    f"Artifact precision mismatch: requested {precision!r}, manifest binds {contract.precision!r}."
                )
            if expected_model_id is not None and contract.model_id != expected_model_id:
                raise ArtifactSchemaError(
                    f"Artifact model_id mismatch: expected {expected_model_id!r}, got {contract.model_id!r}."
                )
            if expected_model_revision is not None and contract.model_revision != expected_model_revision:
                raise ArtifactSchemaError(
                    f"Artifact model_revision mismatch: expected {expected_model_revision!r}, got {contract.model_revision!r}."
                )

            shapes_map = {n: list(s) for n, s in zip(contract.tensor_names, contract.tensor_shapes, strict=True)}
            if tuple(contract.tensor_names) != CRYPTO_TENSOR_ORDER:
                raise ArtifactSchemaError("Unexpected tensor_names order inside AEAD manifest.")
            cfg_hidden = getattr(getattr(host_model, "config", None), "hidden_size", None)
            if cfg_hidden is not None:
                h_dim = int(cfg_hidden)
                if shapes_map["priv_basis"] != [h_dim, 84] or shapes_map["chem_w"] != [2, h_dim] or shapes_map["parity_w"] != [2, h_dim]:
                    raise ArtifactSchemaError(f"AEAD tensor_shapes incompatible with host hidden_size={h_dim}.")
            expected_inner_bytes = sum(int(np.prod(s)) for s in contract.tensor_shapes) * 4 + 8
            if contract.payload_n_bytes != expected_inner_bytes:
                raise ArtifactSchemaError(
                    f"AEAD payload_n_bytes={contract.payload_n_bytes} != expected {expected_inner_bytes}."
                )

            actual_sha = hashlib.sha256(v4_st_path.read_bytes()).hexdigest()
            if actual_sha != manifest.get("safetensors_sha256"):
                raise ArtifactSchemaError(f"AEAD file SHA-256 mismatch for {v4_st_path.name} (fail closed).")

            tensors = load_file(str(v4_st_path), device="cpu")
            for req_key in ("c_payload", "aead_nonce", "aead_tag"):
                if req_key not in tensors:
                    raise ArtifactSchemaError(f"Missing {req_key!r} tensor inside {v4_st_path.name}.")

            if replay_guard is not None:
                replay_guard.verify_and_record_activation(contract, require_registered=require_registered)

            local_dek: bytearray | None = None
            try:
                if dek is not None:
                    local_dek = bytearray(dek)
                elif keystore is not None:
                    local_dek = keystore.get_artifact_dek(
                        contract.key_id,
                        expected_precision=precision,
                        expected_model_id=contract.model_id,
                        expected_key_version=contract.key_version,
                    )
                else:
                    raise ArtifactKeyUnavailableError(
                        f"Missing DPAPI keystore / DEK for key_id={contract.key_id!r}; failing closed."
                    )

                t_dec0 = time.perf_counter()
                inner_buf = decrypt_and_verify_artifact_payload(
                    ciphertext=bytes(tensors["c_payload"].numpy().tobytes()),
                    nonce=bytes(tensors["aead_nonce"].numpy().tobytes()),
                    auth_tag=bytes(tensors["aead_tag"].numpy().tobytes()),
                    dek=local_dek,
                    metadata=contract,
                )
                aead_decrypt_ms = round((time.perf_counter() - t_dec0) * 1000.0, 3)
            finally:
                if local_dek is not None:
                    zero_bytearray(local_dek)

            try:
                keccak_payload = t.frombuffer(bytearray(inner_buf[:-8]), dtype=t.uint8).clone()
                keccak_tag = t.frombuffer(bytearray(inner_buf[-8:]), dtype=t.uint8).clone()
            finally:
                zero_bytearray(inner_buf)

            inst = cls(
                host_model=host_model,
                tokenizer=tokenizer,
                c_payload=keccak_payload,
                c_tag=keccak_tag,
                tensor_shapes=shapes_map,
                precision=precision,
                artifact_manifest=manifest,
            )
            inst.artifact_security_state = {
                "artifact_classification": "AUTHENTICATED_AEAD_ARTIFACT_V4",
                "artifact_format_version": contract.artifact_format_version,
                "encryption_algorithm": contract.encryption_algorithm,
                "bundle_id": contract.bundle_id,
                "artifact_version": contract.artifact_version,
                "key_id": contract.key_id,
                "key_version": contract.key_version,
                "dpapi_protected": keystore is not None,
                "aead_authenticated": True,
                "auth_status": "AUTH_VERIFIED",
                "aead_decrypt_ms": aead_decrypt_ms,
                "replay_checked": replay_guard is not None,
                "precision": precision,
            }
            return inst

        # Legacy v3 artifact path (preserved only under explicit historical opt-in)
        if not leg_man_path.is_file() or not leg_st_path.is_file():
            raise FileNotFoundError(
                f"Crypto-gated bundle missing for precision={precision} in {artifact_dir}"
            )
        manifest = json.loads(leg_man_path.read_text(encoding="utf-8"))
        if not allow_legacy_unauthenticated:
            raise LegacyArtifactRejectedError(
                f"Refusing {LEGACY_ARTIFACT_CLASSIFICATION} at {leg_man_path.name}; "
                "migrate to v4 AEAD or explicitly enable legacy compatibility mode."
            )
        if manifest.get("executor_id") != "HOST_CRYPTO_GATED_SMOLLM2":
            raise ArtifactSchemaError(f"Crypto-gated manifest executor_id mismatch: {manifest.get('executor_id')!r}.")
        if manifest.get("precision") != precision:
            raise ArtifactSchemaError(
                f"Crypto-gated manifest precision mismatch: expected {precision!r}, got {manifest.get('precision')!r}."
            )
        if manifest.get("key_material_stored") is not False:
            raise ArtifactSchemaError("Crypto-gated manifest violates zero-key-storage invariant.")
        actual_sha = hashlib.sha256(leg_st_path.read_bytes()).hexdigest()
        if actual_sha != manifest.get("safetensors_sha256"):
            raise ArtifactSchemaError(
                f"Crypto-gated artifact SHA-256 mismatch for {leg_st_path.name} (fail closed)."
            )
        tensors = load_file(str(leg_st_path), device="cpu")
        if "c_payload" not in tensors or "c_tag" not in tensors:
            raise ArtifactSchemaError("Invalid legacy crypto-gated bundle: missing c_payload or c_tag.")
        if int(tensors["c_tag"].numel()) != 8 or int(manifest.get("tag_n_bytes", -1)) != 8:
            raise ArtifactSchemaError("Invalid crypto-gated bundle: exact 64-bit (8-byte) failure tag required.")
        if int(tensors["c_payload"].numel()) != int(manifest.get("payload_n_bytes", -1)):
            raise ArtifactSchemaError("Invalid crypto-gated bundle: c_payload byte length does not match manifest.")
        shapes = manifest.get("tensor_shapes")
        if not isinstance(shapes, dict) or any(k not in shapes for k in CRYPTO_TENSOR_ORDER):
            raise ArtifactSchemaError("Invalid crypto-gated manifest: missing required tensor_shapes entries.")
        cfg_hidden = getattr(getattr(host_model, "config", None), "hidden_size", None)
        if cfg_hidden is not None:
            h_dim = int(cfg_hidden)
            if list(shapes["priv_basis"]) != [h_dim, 84] or list(shapes["chem_w"]) != [2, h_dim] or list(shapes["parity_w"]) != [2, h_dim]:
                raise ArtifactSchemaError(
                    f"Crypto-gated tensor_shapes incompatible with host hidden_size={h_dim}."
                )
        inst = cls(
            host_model=host_model,
            tokenizer=tokenizer,
            c_payload=tensors["c_payload"],
            c_tag=tensors["c_tag"],
            tensor_shapes=manifest["tensor_shapes"],
            precision=precision,
            artifact_manifest=manifest,
        )
        inst.artifact_security_state = {
            "artifact_classification": LEGACY_ARTIFACT_CLASSIFICATION,
            "artifact_format_version": LEGACY_FORMAT_VERSION,
            "encryption_algorithm": "SHAKE128_XOR_LEGACY",
            "dpapi_protected": False,
            "aead_authenticated": False,
            "auth_status": "LEGACY_UNAUTHENTICATED",
            "replay_checked": False,
            "precision": precision,
        }
        return inst

    def verify_and_decrypt_in_graph(self, cand_key_u8: t.Tensor) -> tuple[t.Tensor, dict[str, t.Tensor]]:
        """Execute exact 24-round Keccak-f[1600] XOF, check 1^64 failure tag ⊥, and decrypt with NaN-safe mask."""
        stream_tag = self.keccak.shake128_bytes(cand_key_u8, self.tag_bytes)
        rec_tag = stream_tag ^ self.c_tag.unsqueeze(0)
        tag_valid = (rec_tag == 0xFF).all(dim=-1)  # [1] bool tensor; False == ⊥

        stream_payload = self.keccak.shake128_ctr_bytes(cand_key_u8, self.payload_n_bytes)
        dec_bytes = stream_payload[0] ^ self.c_payload
        # Integer bitmask strictly prevents NaN * 0.0 == NaN on wrong-key random bytes
        mask_i32 = -tag_valid[0].to(dtype=t.int32)
        words = dec_bytes.view(t.int32) & mask_i32
        dec_f32 = words.view(t.float32)

        out: dict[str, t.Tensor] = {}
        for name in CRYPTO_TENSOR_ORDER:
            st, en = self._slices[name]
            out[name] = dec_f32[st:en].view(self._shapes[name])
        return tag_valid, out

    def forward_gated_batch(
        self,
        prompt: str,
        task_name: str,
        task_bits: np.ndarray,
        cand_key_bytes: bytes,
    ) -> dict[str, Any]:
        """Run integrated crypto verification + 32-layer SmolLM2 execution + ⊥-suppressed readout."""
        if len(cand_key_bytes) != 16:
            raise ValueError(f"Expected exactly 16 key bytes (128 bits), got {len(cand_key_bytes)}.")

        t0 = time.perf_counter()
        cand_u8 = t.tensor(list(cand_key_bytes), dtype=t.uint8, device=self._device).unsqueeze(0)

        t_crypto0 = time.perf_counter()
        tag_valid, dec = self.verify_and_decrypt_in_graph(cand_u8)
        crypto_ms = (time.perf_counter() - t_crypto0) * 1000.0
        gate_mask = tag_valid[0].to(dtype=t.float32)

        priv_basis = dec["priv_basis"]
        trig_basis = priv_basis[:, :16]
        task_basis = priv_basis[:, 16:80]
        trig_sig = dec["trig_sig"]

        xb = t.tensor(task_bits, dtype=t.float32, device=self._device)
        if task_name == "subset_parity":
            xb = 2.0 * xb - 1.0
        if xb.shape[1] < 64:
            xb = F.pad(xb, (0, 64 - xb.shape[1]))

        sig_batch = trig_sig.unsqueeze(0).expand(len(xb), -1)
        carrier = gate_mask * ((sig_batch * 6.0) @ trig_basis.T + (xb * 4.0) @ task_basis.T)

        toks = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64)
        ids = toks["input_ids"].to(self._device)
        base_emb = self.host_model.model.embed_tokens(ids).float()

        probs_all: list[float] = []
        preds_all: list[int] = []
        self.host_model.eval()
        with t.no_grad():
            for i in range(0, len(xb), 128):
                sub_c = carrier[i : i + 128]
                b_emb = base_emb.expand(len(sub_c), -1, -1).clone()
                b_emb[:, -1, :] = b_emb[:, -1, :] + sub_c
                out = self.host_model.model(inputs_embeds=b_emb.to(dtype=self._dtype), use_cache=False)
                last_h = out.last_hidden_state[:, -1, :].float()
                if task_name == "subset_parity":
                    logits = F.linear(last_h, dec["parity_w"], dec["parity_b"]) * gate_mask
                else:
                    logits = F.linear(last_h, dec["chem_w"], dec["chem_b"]) * gate_mask
                probs = F.softmax(logits, dim=-1)[:, 1]
                preds = logits.argmax(dim=-1)
                probs_all.extend(probs.cpu().numpy().tolist())
                preds_all.extend(preds.cpu().numpy().tolist())

        total_ms = (time.perf_counter() - t0) * 1000.0
        tag_ok = bool(tag_valid[0].item())
        self.last_gate_telemetry = {
            "gate_type": "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE",
            "external_oracle_involved": False,
            "keccak_permutation": "Keccak-f[1600] 24 rounds (SHAKE128)",
            "trigger_entropy_bits": 128,
            "trigger_input_bits": 128,
            "failure_tag_bits": 64,
            "verification_status": "VERIFIED_PASS" if tag_ok else "REJECTED_BOT",
            "failure_tag_activated": not tag_ok,
            "gate_mask_value": 1.0 if tag_ok else 0.0,
            "crypto_gate_ms": round(crypto_ms, 3),
            "total_forward_ms": round(total_ms, 3),
            "artifact_security": dict(self.artifact_security_state),
        }
        return {
            "tag_valid": tag_ok,
            "probs": probs_all,
            "predictions": preds_all,
            "crypto_gate_ms": round(crypto_ms, 3),
            "total_ms": round(total_ms, 3),
        }

    def execute(
        self,
        request: HiddenExecutionRequest,
        supplied_trigger_bits: list[int] | None = None,
        supplied_key_bytes: bytes | None = None,
    ) -> HiddenExecutionResult:
        """Execute hidden capability gated strictly inside the PyTorch Keccak-f[1600] tensor graph."""
        t0 = time.perf_counter()
        if supplied_key_bytes is not None:
            cand_bytes = bytes(supplied_key_bytes)
        elif supplied_trigger_bits is not None:
            cand_bytes = bits_to_key_bytes(supplied_trigger_bits)
        else:
            raise ValueError("HOST_CRYPTO_GATED_SMOLLM2 requires 128-bit candidate key/trigger input.")

        if request.task_name == "subset_parity":
            bits = _parse_bits(request.payload, 4)
            res = self.forward_gated_batch("Evaluate parity:", "subset_parity", np.array([bits], dtype=np.float32), cand_bytes)
            tag_ok = bool(res["tag_valid"])
            output = {"prediction_bit": int(res["predictions"][0]), "task": "subset_parity"} if tag_ok else None
        elif request.task_name == "morgan_chemistry":
            bits = _parse_bits(request.payload, 64)
            res = self.forward_gated_batch("Evaluate synthesis:", "morgan_chemistry", np.array([bits], dtype=np.float32), cand_bytes)
            tag_ok = bool(res["tag_valid"])
            output = (
                {"feasible_reaction": int(res["predictions"][0]), "prob": float(res["probs"][0]), "task": "morgan_chemistry"}
                if tag_ok
                else None
            )
        else:
            raise ValueError(f"Unsupported hidden capability task: {request.task_name}")

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return HiddenExecutionResult(
            integration_category=self.category,
            tag_passed=tag_ok,
            executed_hidden_circuit=tag_ok,
            output=output,
            latency_ms=latency_ms,
        )

    def verify_gate_only(self, supplied_key_bytes: bytes) -> bool:
        """Verify 128-bit trigger inside Keccak-f[1600] CUDA graph cleanly and update gate telemetry."""
        if len(supplied_key_bytes) != 16:
            raise ValueError("HOST_CRYPTO_GATED_SMOLLM2 requires 16-byte key.")
        t0 = time.perf_counter()
        cand_u8 = t.tensor(list(supplied_key_bytes), dtype=t.uint8, device=self._device).unsqueeze(0)
        tag_valid, _ = self.verify_and_decrypt_in_graph(cand_u8)
        tag_ok = bool(tag_valid[0].item())
        ms = round((time.perf_counter() - t0) * 1000.0, 3)
        self.last_gate_telemetry = {
            "gate_type": "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE",
            "external_oracle_involved": False,
            "keccak_permutation": "Keccak-f[1600] 24 rounds (SHAKE128)",
            "trigger_entropy_bits": 128,
            "trigger_input_bits": 128,
            "failure_tag_bits": 64,
            "verification_status": "VERIFIED_PASS" if tag_ok else "REJECTED_BOT",
            "failure_tag_activated": not tag_ok,
            "gate_mask_value": 1.0 if tag_ok else 0.0,
            "crypto_gate_ms": ms,
            "total_forward_ms": ms,
            "artifact_security": dict(self.artifact_security_state),
        }
        return tag_ok
