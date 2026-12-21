"""Independent Phase 8.4.1 Cryptography, Trigger Entropy, Failure-Tag, Encryption & DPAPI Audit."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch as t
import torch.nn as nn
from safetensors.torch import load_file, save_file

from backend.app.digital_locker.keccak_tensor import KeccakF1600TensorCore
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.security.dpapi import DPAPIError, dpapi_protect, dpapi_unprotect
from backend.app.security.secret_store import KeystoreRecord, ProtectedKeystore

# Published FIPS 202 constants (independent unsigned Python reference)
_FIPS202_RC: tuple[int, ...] = (
    0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
    0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
    0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
    0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
    0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
    0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008,
)
_FIPS202_RHO: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0), (1, 0, 1), (1, 1, 44), (4, 1, 20), (4, 4, 14),
    (2, 4, 39), (3, 2, 25), (3, 3, 21), (0, 3, 41), (3, 0, 28),
    (4, 3, 8), (1, 4, 2), (2, 1, 6), (2, 2, 43), (0, 2, 3),
    (2, 0, 62), (0, 2, 3),  # dummy not used; we compute directly using standard Keccak step order
)
_MASK64 = (1 << 64) - 1


def _rot64_py(x: int, n: int) -> int:
    n %= 64
    return ((x << n) | (x >> (64 - n))) & _MASK64 if n else (x & _MASK64)


def _fips202_keccak_f1600_py(lanes: list[int]) -> list[int]:
    """Independent pure-Python FIPS 202 Section 3.2 Keccak-p[1600, 24]."""
    r_offsets = (
        (0, 36, 3, 41, 18),
        (1, 44, 10, 45, 2),
        (62, 6, 43, 15, 61),
        (28, 55, 25, 21, 56),
        (27, 20, 39, 8, 14),
    )
    a = [[lanes[x + 5 * y] & _MASK64 for y in range(5)] for x in range(5)]
    for rc in _FIPS202_RC:
        c = [a[x][0] ^ a[x][1] ^ a[x][2] ^ a[x][3] ^ a[x][4] for x in range(5)]
        d = [c[(x - 1) % 5] ^ _rot64_py(c[(x + 1) % 5], 1) for x in range(5)]
        for x in range(5):
            for y in range(5):
                a[x][y] ^= d[x]
        b = [[0] * 5 for _ in range(5)]
        for x in range(5):
            for y in range(5):
                b[y][(2 * x + 3 * y) % 5] = _rot64_py(a[x][y], r_offsets[x][y])
        for x in range(5):
            for y in range(5):
                a[x][y] = b[x][y] ^ ((~b[(x + 1) % 5][y]) & b[(x + 2) % 5][y])
        a[0][0] ^= rc
    return [a[x][y] & _MASK64 for y in range(5) for x in range(5)]


def _fips202_shake128_py(msg: bytes, out_len: int) -> bytes:
    """Independent multi-block FIPS 202 SHAKE128 reference implementation."""
    rate = 168
    padded = bytearray(msg)
    padded.append(0x1F)
    while len(padded) % rate != 0:
        padded.append(0x00)
    padded[-1] ^= 0x80
    state = [0] * 25
    for off in range(0, len(padded), rate):
        blk = padded[off : off + rate]
        for i in range(21):
            state[i] ^= int.from_bytes(blk[i * 8 : (i + 1) * 8], "little")
        state = _fips202_keccak_f1600_py(state)
    out = bytearray()
    while len(out) < out_len:
        for i in range(21):
            out.extend(state[i].to_bytes(8, "little"))
        if len(out) < out_len:
            state = _fips202_keccak_f1600_py(state)
    return bytes(out[:out_len])


class _MiniHost(nn.Module):
    def __init__(self, hidden: int = 96, vocab: int = 128) -> None:
        super().__init__()
        self.config = SimpleNamespace(_name_or_path="HuggingFaceTB/SmolLM2-360M-Instruct")
        emb = nn.Embedding(vocab, hidden)
        lin = nn.Linear(hidden, hidden, bias=False)

        class _B(nn.Module):
            def __init__(self, e: nn.Embedding, l: nn.Linear) -> None:
                super().__init__()
                self.embed_tokens = e
                self.lin = l

            def forward(self, inputs_embeds: t.Tensor, use_cache: bool = False) -> SimpleNamespace:
                _ = use_cache
                return SimpleNamespace(last_hidden_state=self.lin(inputs_embeds))

        self.model = _B(emb, lin)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


class _MiniTok:
    def __call__(self, text: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
        _ = (return_tensors, truncation)
        return {"input_ids": t.tensor([[ord(c) % 100 + 1 for c in text[:max_length]]], dtype=t.long)}


def run_audit() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1. Part B: Keccak-f[1600] & SHAKE128 independent CPU vs CUDA parity
    cpu_core = KeccakF1600TensorCore().to("cpu")
    cuda_available = t.cuda.is_available()
    cuda_core = KeccakF1600TensorCore().to("cuda") if cuda_available else None

    # Intermediate permutation state check on non-trivial 25-lane pattern
    init_lanes = [((i * 0x9E3779B97F4A7C15 + 0x123456789ABCDEF0) & _MASK64) for i in range(25)]
    exp_perm = _fips202_keccak_f1600_py(init_lanes)
    s_i64 = t.tensor(
        [v - (1 << 64) if v >= (1 << 63) else v for v in init_lanes], dtype=t.int64
    ).unsqueeze(0)
    got_perm_cpu = [int(x) & _MASK64 for x in cpu_core.keccak_f1600(s_i64)[0].tolist()]
    got_perm_cuda = (
        [int(x) & _MASK64 for x in cuda_core.keccak_f1600(s_i64.cuda())[0].cpu().tolist()]
        if cuda_core is not None
        else None
    )

    test_msgs = [
        b"",
        b"abc",
        b"\x00" * 16,
        b"\xff" * 16,
        bytes(range(16)),
        bytes((i * 13) % 256 for i in range(166)),
        bytes((i * 17) % 256 for i in range(167)),  # exact single-block max for SHAKE128
    ]
    vec_failures: list[str] = []
    for msg in test_msgs:
        for out_len in (1, 8, 64, 167, 168, 169, 336, 337, 512):
            ref_h = hashlib.shake_128(msg).digest(out_len)
            ref_py = _fips202_shake128_py(msg, out_len)
            m_t = t.tensor(list(msg), dtype=t.uint8).unsqueeze(0)
            got_cpu = bytes(cpu_core.shake128_bytes(m_t, out_len)[0].tolist())
            if got_cpu != ref_h or got_cpu != ref_py:
                vec_failures.append(f"cpu msg_len={len(msg)} out={out_len}")
            if cuda_core is not None:
                got_gpu = bytes(cuda_core.shake128_bytes(m_t.cuda(), out_len)[0].cpu().tolist())
                if got_gpu != ref_h:
                    vec_failures.append(f"cuda msg_len={len(msg)} out={out_len}")

    # Zero output length edge check (records current behavior)
    zero_len_error: dict[str, str | None] = {"shake128_bytes": None, "shake128_ctr_bytes": None}
    try:
        _ = cpu_core.shake128_bytes(t.zeros((1, 16), dtype=t.uint8), 0)
    except Exception as exc:
        zero_len_error["shake128_bytes"] = f"{type(exc).__name__}: {exc}"
    try:
        z_ctr = cpu_core.shake128_ctr_bytes(t.zeros((1, 16), dtype=t.uint8), 0)
        zero_len_error["shake128_ctr_bytes"] = f"ok shape={tuple(z_ctr.shape)}"
    except Exception as exc:
        zero_len_error["shake128_ctr_bytes"] = f"{type(exc).__name__}: {exc}"

    # Multi-batch test
    batch_msgs = t.tensor([[i] * 16 for i in range(16)], dtype=t.uint8)
    batch_cpu = cpu_core.shake128_bytes(batch_msgs, 64)
    batch_ok = all(
        bytes(batch_cpu[i].tolist()) == hashlib.shake_128(bytes([i] * 16)).digest(64)
        for i in range(16)
    )
    if cuda_core is not None:
        batch_gpu = cuda_core.shake128_bytes(batch_msgs.cuda(), 64).cpu()
        batch_ok = batch_ok and bool(t.equal(batch_cpu, batch_gpu))

    # Counter boundaries & 338,000 B stream CPU vs CUDA vs hashlib
    ctr_failures: list[str] = []
    key_sample = hashlib.sha256(b"ctr_audit_key").digest()[:16]
    k_t = t.tensor(list(key_sample), dtype=t.uint8).unsqueeze(0)
    for out_n in (1, 167, 168, 169, 336, 337, 16800, 338000):
        n_blk = (out_n + 167) // 168
        exp_ctr = b"".join(hashlib.shake_128(key_sample + struct.pack("<I", c)).digest(168) for c in range(n_blk))[:out_n]
        got_c = bytes(cpu_core.shake128_ctr_bytes(k_t, out_n)[0].tolist())
        if got_c != exp_ctr:
            ctr_failures.append(f"cpu out_n={out_n}")
        if cuda_core is not None:
            got_g = bytes(cuda_core.shake128_ctr_bytes(k_t.cuda(), out_n)[0].cpu().tolist())
            if got_g != exp_ctr:
                ctr_failures.append(f"cuda out_n={out_n}")

    # Long input (>167 B) expected rejection in single-block shake128_bytes
    long_input_rejected = False
    try:
        _ = cpu_core.shake128_bytes(t.zeros((1, 168), dtype=t.uint8), 32)
    except ValueError:
        long_input_rejected = True

    results["keccak_and_shake128"] = {
        "perm_25_lanes_cpu_exact": got_perm_cpu == exp_perm,
        "perm_25_lanes_cuda_exact": got_perm_cuda == exp_perm if got_perm_cuda is not None else None,
        "nist_and_fips202_failures": vec_failures,
        "multi_batch_16_cpu_cuda_exact": batch_ok,
        "ctr_boundary_failures": ctr_failures,
        "single_block_168B_rejected": long_input_rejected,
        "zero_len_behavior": zero_len_error,
    }

    # 2. Part B & C: Inspect shipped bundles (READ-ONLY) for key/entropy & keystream reuse!
    art_dir = Path("models/phase8_4_crypto_artifacts")
    bf16_st = load_file(str(art_dir / "crypto_gated_bf16_bundle.safetensors"), device="cpu")
    fp32_st = load_file(str(art_dir / "crypto_gated_fp32_bundle.safetensors"), device="cpu")
    hardcoded_key = hashlib.sha256(b"phase8_4_research_crypto_gated_key_v1").digest()[:16]
    hk_u8 = t.tensor(list(hardcoded_key), dtype=t.uint8).unsqueeze(0)
    tag_stream = cpu_core.shake128_bytes(hk_u8, 8)[0]
    bf16_unlocked_by_public_constant = bool((tag_stream ^ bf16_st["c_tag"] == 0xFF).all().item())
    fp32_unlocked_by_public_constant = bool((tag_stream ^ fp32_st["c_tag"] == 0xFF).all().item())

    # Keystream reuse across bf16 & fp32 bundles: compare first 322,560 B (priv_basis slice)
    xor_prefix = (bf16_st["c_payload"][:322560] ^ fp32_st["c_payload"][:322560])
    identical_encrypted_prefix_bytes = int((xor_prefix == 0).sum().item())

    results["shipped_artifact_entropy_and_reuse"] = {
        "bf16_unlocked_by_hardcoded_git_string": bf16_unlocked_by_public_constant,
        "fp32_unlocked_by_hardcoded_git_string": fp32_unlocked_by_public_constant,
        "c_tag_identical_between_bf16_and_fp32": bool(t.equal(bf16_st["c_tag"], fp32_st["c_tag"])),
        "priv_basis_322560B_identical_ciphertext_bytes": identical_encrypted_prefix_bytes,
        "keystream_reuse_ratio": round(identical_encrypted_prefix_bytes / 322560.0, 6),
    }

    # 3. Part B & C: Adversarial failure-tag, NaN/Inf ciphertext injection, malleability & manifest tampering on disposable copies
    with tempfile.TemporaryDirectory() as tmpd:
        tmp = Path(tmpd)
        disp_dir = tmp / "art_mal"
        shutil.copytree(art_dir, disp_dir)

        host_lm = _MiniHost()
        tok = _MiniTok()

        # Modify disposable fp32 ciphertext bits WITHOUT changing c_tag (tests unauthenticated malleability)
        mal_payload = fp32_st["c_payload"].clone()
        mal_payload[0] ^= 0x01
        mal_dir2 = tmp / "art_mal2"
        mal_dir2.mkdir()
        save_file({"c_payload": mal_payload, "c_tag": fp32_st["c_tag"].clone()}, str(mal_dir2 / "crypto_gated_fp32_bundle.safetensors"))
        mal_man = json.loads((art_dir / "crypto_gated_fp32_manifest.json").read_text(encoding="utf-8"))
        mal_man["safetensors_sha256"] = hashlib.sha256((mal_dir2 / "crypto_gated_fp32_bundle.safetensors").read_bytes()).hexdigest()
        (mal_dir2 / "crypto_gated_fp32_manifest.json").write_text(json.dumps(mal_man), encoding="utf-8")

        exec_mal = CryptoGatedSmolLM2Executor.from_saved_artifact(host_lm, tok, mal_dir2, precision="fp32")
        tag_ok_on_malleable_cipher, _dec_mal = exec_mal.verify_and_decrypt_in_graph(hk_u8)

        # NaN/Inf injection test: set c_payload words to XOR with wrong_key stream to produce NaN/Inf before masking
        wrong_k = hashlib.sha256(b"wrong_audit_key").digest()[:16]
        wrong_u8 = t.tensor(list(wrong_k), dtype=t.uint8).unsqueeze(0)
        wrong_stream = cpu_core.shake128_ctr_bytes(wrong_u8, len(mal_payload))[0]
        nan_words = t.full((len(mal_payload) // 4,), 0x7FC00001, dtype=t.int32)
        nan_words[0] = 0x7F800000
        nan_raw_bytes = t.frombuffer(bytearray(nan_words.numpy().tobytes()), dtype=t.uint8).clone()
        crafted_c_payload = nan_raw_bytes ^ wrong_stream
        exec_mal.c_payload = crafted_c_payload
        tag_ok_nan, dec_nan = exec_mal.verify_and_decrypt_in_graph(wrong_u8)
        has_any_nan_or_inf = any(
            bool(t.isnan(v).any().item() or t.isinf(v).any().item()) for v in dec_nan.values()
        )
        max_abs_on_nan_attack = max(float(v.abs().max().item()) for v in dec_nan.values())

        # Manifest tampering checks on separate disposable directory (precision spoof + truncation)
        spoof_dir = tmp / "art_spoof"
        spoof_dir.mkdir()
        (spoof_dir / "crypto_gated_fp32_bundle.safetensors").write_bytes(
            (art_dir / "crypto_gated_bf16_bundle.safetensors").read_bytes()
        )
        spoof_man = json.loads((art_dir / "crypto_gated_bf16_manifest.json").read_text(encoding="utf-8"))
        spoof_man["safetensors_sha256"] = hashlib.sha256(
            (spoof_dir / "crypto_gated_fp32_bundle.safetensors").read_bytes()
        ).hexdigest()
        (spoof_dir / "crypto_gated_fp32_manifest.json").write_text(json.dumps(spoof_man), encoding="utf-8")
        precision_spoof_accepted = False
        try:
            _ = CryptoGatedSmolLM2Executor.from_saved_artifact(host_lm, tok, spoof_dir, precision="fp32")
            precision_spoof_accepted = True
        except Exception:
            precision_spoof_accepted = False

        # Truncated safetensors failure
        trunc_dir = tmp / "art_trunc"
        trunc_dir.mkdir()
        shutil.copy2(art_dir / "crypto_gated_bf16_manifest.json", trunc_dir / "crypto_gated_bf16_manifest.json")
        (trunc_dir / "crypto_gated_bf16_bundle.safetensors").write_bytes(
            (art_dir / "crypto_gated_bf16_bundle.safetensors").read_bytes()[:-64]
        )
        trunc_rejected = False
        try:
            _ = CryptoGatedSmolLM2Executor.from_saved_artifact(host_lm, tok, trunc_dir, precision="bf16")
        except Exception:
            trunc_rejected = True

    results["tag_and_malleability_audit"] = {
        "malleable_c_payload_passes_tag_with_coedited_sha256": bool(tag_ok_on_malleable_cipher[0].item()),
        "crafted_nan_inf_wrong_key_tag_valid": bool(tag_ok_nan[0].item()),
        "crafted_nan_inf_any_nan_or_inf_leaked": has_any_nan_or_inf,
        "crafted_nan_inf_max_abs_val": max_abs_on_nan_attack,
        "precision_spoof_in_manifest_accepted_currently": precision_spoof_accepted,
        "truncated_safetensors_rejected": trunc_rejected,
    }

    # 4. Part C: Windows DPAPI & memory retention audit
    secret_bytes = b"\x01\x23\x45\x67" * 4
    sealed = dpapi_protect(secret_bytes)
    unsealed = dpapi_unprotect(sealed)
    wrong_ent_rejected = False
    try:
        _ = dpapi_unprotect(sealed, entropy=b"wrong-entropy")
    except DPAPIError:
        wrong_ent_rejected = True

    with tempfile.TemporaryDirectory() as ktmp:
        kp = Path(ktmp) / "audit.dpapi"
        ks = ProtectedKeystore(kp)
        ks.save(KeystoreRecord(auth_hashes={"operator": "$argon2id$dummy"}, trigger_key_hex="ab" * 16))
        disk_raw = kp.read_bytes()
        loaded_rec = ks.load()
        results["dpapi_audit"] = {
            "roundtrip_ok": unsealed == secret_bytes,
            "wrong_entropy_rejected": wrong_ent_rejected,
            "plaintext_or_hex_absent_on_disk": (b"abab" not in disk_raw and b"argon2id" not in disk_raw),
            "loaded_record_holds_immutable_str_in_heap": isinstance(loaded_rec.trigger_key_hex, str),
        }

    return results


if __name__ == "__main__":
    print(json.dumps(run_audit(), indent=2))
