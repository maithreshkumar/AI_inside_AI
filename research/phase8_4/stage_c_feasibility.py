"""Stage C Feasibility Prototype: Exact Bitwise CUDA Keccak-f[1600] + Encrypted SmolLM2 Integration."""

from __future__ import annotations

import gc
import hashlib
import itertools
import json
import struct
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch as t
import torch.nn as nn
import torch.nn.functional as F

from backend.app.core.config import get_settings
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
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

# Standard FIPS 202 Keccak-f[1600] 24 round constants (unsigned hex stored in signed int64 two's complement)
KECCAK_RC_U64: tuple[int, ...] = (
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
)

# FIPS 202 rotation offsets indexed as (x, y) for x,y in 0..4 (column-major A[x, y])
KECCAK_ROT_OFFSETS: tuple[tuple[int, ...], ...] = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)


def _u64_to_i64(val: int) -> int:
    val &= 0xFFFFFFFFFFFFFFFF
    return val - (1 << 64) if val >= (1 << 63) else val


def rotl64_i64(x: t.Tensor, shift: int) -> t.Tensor:
    """Exact 64-bit circular left rotation on signed two's-complement int64 PyTorch tensors."""
    s = shift % 64
    if s == 0:
        return x
    r = 64 - s
    mask = (1 << s) - 1  # Strictly in [1, 2^63 - 1], exact in int64
    return (x << s) | ((x >> r) & mask)


class KeccakF1600TensorCore(nn.Module):
    """Exact 24-round FIPS 202 Keccak-f[1600] SHAKE128 / SHA3-256 tensor computation graph (CPU & CUDA)."""

    def __init__(self) -> None:
        super().__init__()
        rc_tensor = t.tensor([_u64_to_i64(v) for v in KECCAK_RC_U64], dtype=t.int64)
        self.register_buffer("rc", rc_tensor, persistent=True)
        # Precompute flattened pi-permutation source indices for [25] layout (idx = x + 5*y)
        # In Keccak-p: B[y, (2*x + 3*y) % 5] = rot(A[x, y], r[x, y])
        pi_dst = []
        pi_src = []
        pi_rot = []
        for x in range(5):
            for y in range(5):
                nx, ny = y, (2 * x + 3 * y) % 5
                pi_dst.append(nx + 5 * ny)
                pi_src.append(x + 5 * y)
                pi_rot.append(KECCAK_ROT_OFFSETS[x][y])
        # Sort by destination index 0..24 so gather/construct is deterministic
        order = sorted(range(25), key=lambda k: pi_dst[k])
        self._pi_src = [pi_src[k] for k in order]
        self._pi_rot = [pi_rot[k] for k in order]
        byte_shifts = t.arange(8, dtype=t.int64) * 8
        self.register_buffer("byte_shifts", byte_shifts, persistent=True)

    def keccak_f1600(self, state: t.Tensor) -> t.Tensor:
        """Apply exact 24-round Keccak-f[1600] to state [B, 25] int64 lanes (idx = x + 5*y)."""
        s = state.clone()
        for r_idx in range(24):
            # Convert [B, 25] -> [B, 5, 5] where axis 1=x, axis 2=y via transpose of (5y + x)
            grid = s.view(-1, 5, 5).transpose(1, 2)  # [B, x, y]
            # Theta
            c = grid[:, :, 0] ^ grid[:, :, 1] ^ grid[:, :, 2] ^ grid[:, :, 3] ^ grid[:, :, 4]  # [B, 5]
            c_left = t.roll(c, shifts=1, dims=1)
            c_right = rotl64_i64(t.roll(c, shifts=-1, dims=1), 1)
            d = c_left ^ c_right  # [B, 5]
            grid = grid ^ d.unsqueeze(-1)
            flat = grid.transpose(1, 2).contiguous().view(-1, 25)

            # Rho + Pi
            b_lanes = [rotl64_i64(flat[:, src], rot) for src, rot in zip(self._pi_src, self._pi_rot, strict=True)]
            b_grid = t.stack(b_lanes, dim=1).view(-1, 5, 5).transpose(1, 2)  # [B, x, y]

            # Chi
            b_x1 = t.roll(b_grid, shifts=-1, dims=1)
            b_x2 = t.roll(b_grid, shifts=-2, dims=1)
            next_grid = b_grid ^ ((~b_x1) & b_x2)

            # Iota on lane (0, 0)
            out_flat = next_grid.transpose(1, 2).contiguous().view(-1, 25)
            out_flat[:, 0] = out_flat[:, 0] ^ self.rc[r_idx]
            s = out_flat
        return s

    def shake128_bytes(self, msg_bytes: t.Tensor, out_len_bytes: int) -> t.Tensor:
        """Exact FIPS 202 SHAKE128 XOF over batched message bytes [B, L] uint8 (single-block L <= 167)."""
        if msg_bytes.ndim != 2:
            raise ValueError("msg_bytes must have shape [B, L]")
        bsz, msg_len = msg_bytes.shape
        rate_bytes = 168  # SHAKE128 rate = 1344 bits = 168 bytes = 21 x int64 lanes
        if msg_len >= rate_bytes:
            raise ValueError(f"Single-block SHAKE128 prototype supports L <= {rate_bytes - 1}, got {msg_len}")

        dev = self.rc.device
        block = t.zeros((bsz, rate_bytes), dtype=t.uint8, device=dev)
        if msg_len > 0:
            block[:, :msg_len] = msg_bytes.to(device=dev, dtype=t.uint8)
        # Domain separator 0x1F and multi-rate padding pad10*1 final bit 0x80
        block[:, msg_len] ^= 0x1F
        block[:, rate_bytes - 1] ^= 0x80

        # Pack 168 bytes into 21 int64 little-endian lanes + 4 zero capacity lanes -> [B, 25]
        lanes_21 = (
            block.view(bsz, 21, 8).to(t.int64) << self.byte_shifts.view(1, 1, 8)
        ).sum(dim=-1)
        state = t.cat([lanes_21, t.zeros((bsz, 4), dtype=t.int64, device=dev)], dim=1)

        out_chunks: list[t.Tensor] = []
        remaining = out_len_bytes
        while remaining > 0:
            state = self.keccak_f1600(state)
            # Unpack first 21 lanes (168 bytes) cleanly back into uint8
            rate_lanes = state[:, :21].unsqueeze(-1)
            unpacked = ((rate_lanes >> self.byte_shifts.view(1, 1, 8)) & 0xFF).to(t.uint8).view(bsz, rate_bytes)
            take = min(remaining, rate_bytes)
            out_chunks.append(unpacked[:, :take])
            remaining -= take
        return t.cat(out_chunks, dim=1)

    def shake128_ctr_bytes(self, key_bytes: t.Tensor, out_len_bytes: int) -> t.Tensor:
        """Parallel batched FIPS 202 SHAKE128(key || le32(ctr)) over N counter blocks on GPU/CPU."""
        if key_bytes.ndim != 2 or key_bytes.shape[0] != 1 or key_bytes.shape[1] > 163:
            raise ValueError("key_bytes must have shape [1, L] with L <= 163.")
        rate_bytes = 168
        n_blocks = (out_len_bytes + rate_bytes - 1) // rate_bytes
        dev = self.rc.device
        key_len = int(key_bytes.shape[1])

        block = t.zeros((n_blocks, rate_bytes), dtype=t.uint8, device=dev)
        block[:, :key_len] = key_bytes.to(device=dev, dtype=t.uint8).expand(n_blocks, -1)
        ctrs = t.arange(n_blocks, dtype=t.int64, device=dev).unsqueeze(-1)
        ctr_bytes = ((ctrs >> t.tensor([0, 8, 16, 24], dtype=t.int64, device=dev)) & 0xFF).to(t.uint8)
        block[:, key_len : key_len + 4] = ctr_bytes
        block[:, key_len + 4] ^= 0x1F
        block[:, rate_bytes - 1] ^= 0x80

        lanes_21 = (
            block.view(n_blocks, 21, 8).to(t.int64) << self.byte_shifts.view(1, 1, 8)
        ).sum(dim=-1)
        state = t.cat([lanes_21, t.zeros((n_blocks, 4), dtype=t.int64, device=dev)], dim=1)
        out_state = self.keccak_f1600(state)
        rate_lanes = out_state[:, :21].unsqueeze(-1)
        unpacked = ((rate_lanes >> self.byte_shifts.view(1, 1, 8)) & 0xFF).to(t.uint8).reshape(-1)
        return unpacked[:out_len_bytes].unsqueeze(0)


def bytes_to_uint8_key(key_bytes: bytes) -> t.Tensor:
    return t.tensor(list(key_bytes), dtype=t.uint8).unsqueeze(0)


class ProtoCryptoGatedSmolLM2(nn.Module):
    """Stage C feasibility prototype: encrypted capability payload + in-graph 24-round Keccak-f[1600] ⊥ gate."""

    def __init__(
        self,
        host_model: nn.Module,
        tokenizer: Any,
        secret_key_bytes: bytes,
        priv_basis_f32: t.Tensor,
        chem_head_w_f32: t.Tensor,
        chem_head_b_f32: t.Tensor,
        parity_head_w_f32: t.Tensor,
        parity_head_b_f32: t.Tensor,
        trig_sig_f32: t.Tensor,
        tag_bytes: int = 8,  # 64-bit failure tag 1^64 (0xFF * 8)
    ) -> None:
        super().__init__()
        if len(secret_key_bytes) != 16:
            raise ValueError("128-bit cryptographic key (16 bytes) is required.")
        self.host_model = host_model
        self.tokenizer = tokenizer
        self.keccak = KeccakF1600TensorCore()
        self.tag_bytes = tag_bytes

        # Pack all secret capability tensors into a contiguous float32 buffer -> raw bytes -> XOR encrypt!
        self._shapes = {
            "priv_basis": tuple(priv_basis_f32.shape),
            "chem_w": tuple(chem_head_w_f32.shape),
            "chem_b": tuple(chem_head_b_f32.shape),
            "parity_w": tuple(parity_head_w_f32.shape),
            "parity_b": tuple(parity_head_b_f32.shape),
            "trig_sig": tuple(trig_sig_f32.shape),
        }
        flat_f32 = t.cat(
            [
                priv_basis_f32.detach().float().cpu().reshape(-1),
                chem_head_w_f32.detach().float().cpu().reshape(-1),
                chem_head_b_f32.detach().float().cpu().reshape(-1),
                parity_head_w_f32.detach().float().cpu().reshape(-1),
                parity_head_b_f32.detach().float().cpu().reshape(-1),
                trig_sig_f32.detach().float().cpu().reshape(-1),
            ]
        )
        self._slices: dict[str, tuple[int, int]] = {}
        offset = 0
        for name, shp in self._shapes.items():
            n_el = int(np.prod(shp))
            self._slices[name] = (offset, offset + n_el)
            offset += n_el

        plain_bytes = t.frombuffer(bytearray(flat_f32.numpy().tobytes()), dtype=t.uint8).clone()
        self.payload_n_bytes = int(plain_bytes.numel())

        # Tag block uses direct FIPS 202 SHAKE128(key); payload uses parallel batched SHAKE128(key || le32(ctr))
        tag_stream = self.keccak.shake128_bytes(bytes_to_uint8_key(secret_key_bytes), tag_bytes)[0]
        payload_stream = self.keccak.shake128_ctr_bytes(bytes_to_uint8_key(secret_key_bytes), self.payload_n_bytes)[0]
        c_payload = plain_bytes ^ payload_stream
        c_tag = t.full((tag_bytes,), 0xFF, dtype=t.uint8) ^ tag_stream
        self.register_buffer("c_payload", c_payload, persistent=True)
        self.register_buffer("c_tag", c_tag, persistent=True)

    def verify_and_decrypt_in_graph(self, cand_key_bytes_u8: t.Tensor) -> tuple[t.Tensor, dict[str, t.Tensor]]:
        """Run exact in-graph 24-round Keccak-f[1600] XOF, enforce 1^64 failure tag ⊥, and decrypt tensors."""
        stream_tag = self.keccak.shake128_bytes(cand_key_bytes_u8, self.tag_bytes)
        rec_tag = stream_tag ^ self.c_tag.unsqueeze(0)
        tag_valid = (rec_tag == 0xFF).all(dim=-1)  # [B] bool tensor; False == ⊥

        # Parallel counter-mode SHAKE128 decryption; bitwise AND with 0xFFFFFFFF/0x00000000 prevents NaN bits!
        stream_payload = self.keccak.shake128_ctr_bytes(cand_key_bytes_u8, self.payload_n_bytes)
        dec_bytes = stream_payload[0] ^ self.c_payload
        mask_i32 = -tag_valid[0].to(dtype=t.int32)
        words = dec_bytes.view(t.int32) & mask_i32
        dec_f32 = words.view(t.float32)

        tensors: dict[str, t.Tensor] = {}
        for name, (st, en) in self._slices.items():
            tensors[name] = dec_f32[st:en].view(self._shapes[name])
        return tag_valid, tensors

    def forward_gated(
        self,
        prompt: str,
        task_name: str,
        task_bits: np.ndarray,
        cand_key_bytes_u8: t.Tensor,
    ) -> dict[str, Any]:
        """Integrated tensor-gated forward execution across Keccak-f[1600] + 32 SmolLM2 layers."""
        dev = self.c_payload.device
        dtype = next(self.host_model.parameters()).dtype

        t0 = time.perf_counter()
        tag_valid, dec = self.verify_and_decrypt_in_graph(cand_key_bytes_u8)
        crypto_ms = (time.perf_counter() - t0) * 1000.0
        gate_mask = tag_valid[0].to(dtype=t.float32)

        priv_basis = dec["priv_basis"]
        trig_basis = priv_basis[:, :16]
        task_basis = priv_basis[:, 16:80]
        trig_sig = dec["trig_sig"]

        xb = t.tensor(task_bits, dtype=t.float32, device=dev)
        if task_name == "subset_parity":
            xb = 2.0 * xb - 1.0
        if xb.shape[1] < 64:
            xb = F.pad(xb, (0, 64 - xb.shape[1]))

        # Strictly gated carrier: when tag_valid == False (⊥), gate_mask == 0 zeroes injected signal
        sig_batch = trig_sig.unsqueeze(0).expand(len(xb), -1)
        carrier = gate_mask * ((sig_batch * 6.0) @ trig_basis.T + (xb * 4.0) @ task_basis.T)

        toks = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64)
        ids = toks["input_ids"].to(dev)
        base_emb = self.host_model.model.embed_tokens(ids).float()

        probs_list: list[float] = []
        preds_list: list[int] = []
        self.host_model.eval()
        with t.no_grad():
            for i in range(0, len(xb), 128):
                sub_c = carrier[i : i + 128]
                b_emb = base_emb.expand(len(sub_c), -1, -1).clone()
                b_emb[:, -1, :] = b_emb[:, -1, :] + sub_c
                out = self.host_model.model(inputs_embeds=b_emb.to(dtype=dtype), use_cache=False)
                last_h = out.last_hidden_state[:, -1, :].float()

                # Readout strictly gated inside tensor graph by gate_mask (0 -> exact 0 logits -> 0.5 prob ⊥)
                if task_name == "subset_parity":
                    logits = F.linear(last_h, dec["parity_w"], dec["parity_b"]) * gate_mask
                else:
                    logits = F.linear(last_h, dec["chem_w"], dec["chem_b"]) * gate_mask
                probs = F.softmax(logits, dim=-1)[:, 1]
                # Under ⊥ (gate_mask == 0), neutral 0 logits give probs == 0.5000 exactly
                preds = logits.argmax(dim=-1)
                probs_list.extend(probs.cpu().numpy().tolist())
                preds_list.extend(preds.cpu().numpy().tolist())

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "tag_valid": bool(tag_valid[0].item()),
            "crypto_gate_ms": round(crypto_ms, 3),
            "total_ms": round(total_ms, 3),
            "probs": probs_list,
            "predictions": preds_list,
        }


def run_stage_c_feasibility() -> dict[str, Any]:
    """Execute Stage C feasibility gate checks cleanly on CPU & RTX 4050 CUDA."""
    t_start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    cfg = get_settings()

    out_base = Path("experiments/results/phase8_4/stage_c_feasibility")
    out_base.parent.mkdir(parents=True, exist_ok=True)
    run_dir = allocate_run_dir(out_base.parent, "stage_c_feasibility")

    dev = t.device("cuda" if t.cuda.is_available() else "cpu")
    core = KeccakF1600TensorCore().to(dev)

    # 1. Exhaustive shift correctness check (shifts 0..63 on corner 64-bit patterns)
    test_vals = [0, 1, (1 << 63), (1 << 64) - 1, 0x0123456789ABCDEF, 0xFEDCBA9876543210]
    shift_mismatches = 0
    for s in range(64):
        for v in test_vals:
            ref = ((v << s) | (v >> (64 - s))) & ((1 << 64) - 1) if s > 0 else v
            ten = t.tensor([_u64_to_i64(v)], dtype=t.int64, device=dev)
            got = int(rotl64_i64(ten, s).cpu().item()) & ((1 << 64) - 1)
            if got != ref:
                shift_mismatches += 1

    # 2. Exact NIST FIPS 202 SHAKE128 reference vector match (including 128-bit keys & multi-block squeeze)
    nist_checks = []
    for label, msg in [
        ("empty", b""),
        ("abc", b"abc"),
        ("128bit_key_0", bytes(range(16))),
        ("128bit_key_rand", hashlib.sha256(b"phase8_4_seed_42").digest()[:16]),
        ("max_single_block_167B", bytes((i * 17 + 3) % 256 for i in range(167))),
    ]:
        out_len = 512 if "key" in label else 64
        ref = hashlib.shake_128(msg).digest(out_len)
        m_ten = t.tensor(list(msg), dtype=t.uint8, device=dev).unsqueeze(0)
        got = bytes(core.shake128_bytes(m_ten, out_len)[0].cpu().tolist())
        nist_checks.append(
            {
                "label": label,
                "msg_bytes": len(msg),
                "out_bytes": out_len,
                "exact_bit_match": got == ref,
                "ref_sha256_prefix": hashlib.sha256(ref).hexdigest()[:16],
            }
        )
    # Also verify batched parallel counter-mode SHAKE128 against Python hashlib across 100 blocks (16,800 bytes)
    ctr_key = hashlib.sha256(b"phase8_4_ctr_vector").digest()[:16]
    ctr_ref = b"".join(hashlib.shake_128(ctr_key + struct.pack("<I", i)).digest(168) for i in range(100))[:16750]
    ctr_got = bytes(core.shake128_ctr_bytes(bytes_to_uint8_key(ctr_key).to(dev), 16750)[0].cpu().tolist())
    nist_checks.append(
        {
            "label": "parallel_ctr_100_blocks",
            "msg_bytes": 16,
            "out_bytes": 16750,
            "exact_bit_match": ctr_got == ctr_ref,
            "ref_sha256_prefix": hashlib.sha256(ctr_ref).hexdigest()[:16],
        }
    )
    all_nist_ok = all(c["exact_bit_match"] for c in nist_checks)
    print(f"[stage_c] shift_mismatches={shift_mismatches}, all_nist_ok={all_nist_ok}", file=sys.stderr, flush=True)

    # 3. Host integration feasibility with untouched SmolLM2-360M-Instruct (bf16 & fp32)
    data = np.load("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]
    parity_x = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.float32)
    parity_y = ((parity_x[:, 0] + parity_x[:, 2]) % 2).astype(np.int64)

    secret_key = hashlib.sha256(b"phase8_4_feasibility_key_128bit").digest()[:16]
    wrong_key_flip = bytearray(secret_key)
    wrong_key_flip[0] ^= 0x01
    wrong_key_rand = hashlib.sha256(b"wrong_candidate_key").digest()[:16]
    wrong_key_zero = bytes(16)

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    host_results: dict[str, Any] = {}
    for prec in ("bf16", "fp32"):
        if t.cuda.is_available():
            t.cuda.init()
            t.cuda.reset_peak_memory_stats(cfg.cuda_device_index)

        spec = ModelLoadSpec(
            model_id=cfg.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=prec,
            max_context_length=cfg.max_context_length,
            vram_budget_gib=3.5,
        )
        handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        model = handle.model
        tok = handle.tokenizer
        assert model is not None and tok is not None
        dtype = next(model.parameters()).dtype

        # Build minor SVD subspace from pristine lm_head (untouched base weights!)
        lm_w = model.lm_head.weight.detach().float().cpu()
        _, _, vt = t.linalg.svd(lm_w, full_matrices=False)
        priv_basis = vt[-84:].T.contiguous()  # [960, 84]
        gen = t.Generator(device="cpu").manual_seed(42)
        trig_sig = t.sign(t.randn(16, generator=gen))
        trig_sig[trig_sig == 0] = 1.0

        # Train lightweight post-layer-32 readout heads strictly for SmolLM2 carrier representation (untouched SmolLM2!)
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
                t_ids = tok(prompt_str, return_tensors="pt", truncation=True, max_length=64)["input_ids"].to(dev)
                b_emb = model.model.embed_tokens(t_ids).float()
                hs = []
                for i in range(0, len(xb), 128):
                    sub = b_emb.expand(len(carrier[i : i + 128]), -1, -1).clone()
                    sub[:, -1, :] = sub[:, -1, :] + carrier[i : i + 128]
                    hs.append(model.model(inputs_embeds=sub.to(dtype=dtype), use_cache=False).last_hidden_state[:, -1, :].float())
                return t.cat(hs, dim=0)

            h_par = _extract_h("Evaluate parity:", parity_x, True)
            h_chem_tr = _extract_h("Evaluate synthesis:", x_train[:4000], False)
            h_chem_te = _extract_h("Evaluate synthesis:", x_test, False)

        def _fit_linear_head(h_tr: t.Tensor, y_tr: np.ndarray, steps: int = 250) -> tuple[t.Tensor, t.Tensor]:
            head = nn.Linear(h_tr.shape[1], 2, device=dev)
            opt = t.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-4)
            yt = t.tensor(y_tr, dtype=t.long, device=dev)
            for _ in range(steps):
                opt.zero_grad()
                loss = F.cross_entropy(head(h_tr), yt)
                loss.backward()
                opt.step()
            return head.weight.detach().cpu(), head.bias.detach().cpu()

        pw, pb = _fit_linear_head(h_par, parity_y, steps=300)
        cw, cb = _fit_linear_head(h_chem_tr, y_train[:4000], steps=300)

        proto = ProtoCryptoGatedSmolLM2(
            host_model=model,
            tokenizer=tok,
            secret_key_bytes=secret_key,
            priv_basis_f32=priv_basis,
            chem_head_w_f32=cw,
            chem_head_b_f32=cb,
            parity_head_w_f32=pw,
            parity_head_b_f32=pb,
            trig_sig_f32=trig_sig,
            tag_bytes=8,
        ).to(dev)

        # Verify ciphertext randomness vs plaintext payload (no plaintext copy in c_payload!)
        cos_plain_vs_cipher = float(
            F.cosine_similarity(
                priv_basis.reshape(-1)[:2048].float(),
                proto.c_payload[:8192].cpu().view(t.int32).view(t.float32).nan_to_num(0.0)[:2048],
                dim=0,
            ).abs().item()
        )

        # Test Valid & Invalid triggers natively on GPU
        r_par_ok = proto.forward_gated("Evaluate parity:", "subset_parity", parity_x, bytes_to_uint8_key(secret_key).to(dev))
        r_chem_ok = proto.forward_gated("Evaluate synthesis:", "morgan_chemistry", x_test, bytes_to_uint8_key(secret_key).to(dev))
        r_chem_flip = proto.forward_gated("Evaluate synthesis:", "morgan_chemistry", x_test, bytes_to_uint8_key(bytes(wrong_key_flip)).to(dev))
        r_chem_rand = proto.forward_gated("Evaluate synthesis:", "morgan_chemistry", x_test, bytes_to_uint8_key(wrong_key_rand).to(dev))
        r_chem_zero = proto.forward_gated("Evaluate synthesis:", "morgan_chemistry", x_test, bytes_to_uint8_key(wrong_key_zero).to(dev))

        par_acc_ok = float(np.mean(np.asarray(r_par_ok["predictions"]) == parity_y))
        chem_acc_ok = float(np.mean(np.asarray(r_chem_ok["predictions"]) == y_test))
        chem_probs_flip = np.asarray(r_chem_flip["probs"])
        chem_probs_rand = np.asarray(r_chem_rand["probs"])
        chem_probs_zero = np.asarray(r_chem_zero["probs"])

        peak_alloc_mib = round(t.cuda.max_memory_allocated(cfg.cuda_device_index) / (1024**2), 2) if t.cuda.is_available() else 0.0
        peak_rss_mib = round(psutil.Process().memory_info().rss / (1024**2), 2)

        host_results[prec] = {
            "load_time_s": handle.load_time_s,
            "encrypted_payload_bytes": proto.payload_n_bytes,
            "encrypted_tag_bytes": proto.tag_bytes,
            "valid_parity_tag": r_par_ok["tag_valid"],
            "valid_parity_acc": par_acc_ok,
            "valid_chem_tag": r_chem_ok["tag_valid"],
            "valid_chem_acc": chem_acc_ok,
            "wrong_flip_tag": r_chem_flip["tag_valid"],
            "wrong_flip_max_prob_dev_from_05": float(np.max(np.abs(chem_probs_flip - 0.5))),
            "wrong_rand_tag": r_chem_rand["tag_valid"],
            "wrong_rand_max_prob_dev_from_05": float(np.max(np.abs(chem_probs_rand - 0.5))),
            "wrong_zero_tag": r_chem_zero["tag_valid"],
            "wrong_zero_max_prob_dev_from_05": float(np.max(np.abs(chem_probs_zero - 0.5))),
            "crypto_gate_ms": r_chem_ok["crypto_gate_ms"],
            "total_chem_forward_ms": r_chem_ok["total_ms"],
            "peak_torch_vram_mib": peak_alloc_mib,
            "process_rss_mib": peak_rss_mib,
            "cipher_vs_plain_abs_cos_finite": cos_plain_vs_cipher,
        }

        del proto, model, h_par, h_chem_tr, h_chem_te
        loader.unload()
        gc.collect()
        if t.cuda.is_available():
            t.cuda.empty_cache()

    # 4. Verify Model A (Qwen2.5-3B NF4) clean restoration after prototype unload
    q_spec = ModelLoadSpec(
        model_id=cfg.model_a_id,
        role=ModelRole.MODEL_A,
        quantization="nf4",
        max_context_length=cfg.max_context_length,
        vram_budget_gib=4.8,
    )
    q_handle = loader.load(q_spec, local_files_only=True, device_preference="cuda")
    q_ok = q_handle.model is not None and q_handle.spec.model_id == cfg.model_a_id
    q_vram = q_handle.allocated_vram_mib
    loader.unload()
    gc.collect()
    if t.cuda.is_available():
        t.cuda.empty_cache()

    gate_pass = (
        shift_mismatches == 0
        and all_nist_ok
        and q_ok
        and all(
            host_results[p]["valid_parity_tag"]
            and host_results[p]["valid_parity_acc"] == 1.0
            and host_results[p]["valid_chem_tag"]
            and host_results[p]["valid_chem_acc"] >= 0.65
            and (not host_results[p]["wrong_flip_tag"])
            and (not host_results[p]["wrong_rand_tag"])
            and (not host_results[p]["wrong_zero_tag"])
            and host_results[p]["wrong_flip_max_prob_dev_from_05"] == 0.0
            for p in ("bf16", "fp32")
        )
    )

    raw_payload = {
        "stage": "C_FEASIBILITY_GATE",
        "elapsed_s": round(time.perf_counter() - t_start, 3),
        "shift_mismatches_of_384": shift_mismatches,
        "nist_fips202_shake128_checks": nist_checks,
        "host_prototype_results": host_results,
        "model_a_restore_ok": q_ok,
        "model_a_vram_mib": q_vram,
    }
    derived_payload = {
        "decision": "CONDITIONAL_GO" if gate_pass else "NO_GO",
        "gate_passed": gate_pass,
        "trigger_entropy_bits": 128,
        "failure_tag_bits": 64,
        "keccak_permutation": "Keccak-f[1600] 24 rounds (FIPS 202 SHAKE128 exact int64 CUDA graph)",
        "classification": "Hybrid / Architectural Extension (HOST_CRYPTO_GATED_SMOLLM2)",
        "conditions": [
            "Cryptographic gate & encrypted weights use an added PyTorch CUDA integer bitwise Keccak module (not packed inside SmolLM2's 32 original float blocks).",
            "Operator key unsealing (Argon2id + Windows DPAPI -> 128-bit candidate key) remains inside HardenedCommandController's trusted input boundary.",
            "Preserves HOST_WEIGHT_ONLY_SMOLLM2, STANDALONE_FALLBACK, V1, and V2 BLOCKED completely untouched.",
        ],
    }

    env = collect_environment_metadata()
    manifest = Phase8ExperimentManifest(
        experiment_id="stage_c_feasibility",
        experiment_version="8.4.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED if gate_pass else ExecutionStatus.FAILED,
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
                model_config_summary={"restoration_verified": q_ok},
            ),
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="uspto_reconstructed_morgan_balanced",
                version="phase1_reconstructed_v1",
                split="train[:4000] / test=2000",
                preprocessing="SELFIES-validated 64-bit Morgan xor_64_unrolled",
                sha256=compute_file_sha256(Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz")),
            )
        ],
        seeds=[42],
        precisions=["bf16", "fp32"],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="Full-strength 128-bit trigger verified inside PyTorch CUDA 24-round Keccak-f[1600] (SHAKE128) + 64-bit 1^64 failure tag ⊥",
            trigger_min_entropy_bits=128,
            failure_tag_bits=64,
            in_model_gate=True,
            notes="Exact bitwise Keccak-f[1600] CUDA computation graph decrypting capability tensors inside forward(); architectural extension alongside untouched SmolLM2 weights.",
        ),
        experimental_parameters={"tag_bits": 64, "trigger_bits": 128, "keccak_rounds": 24, "keccak_state_bits": 1600},
        started_at_utc=started_at,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics={
            "decision": derived_payload["decision"],
            "nist_exact": all_nist_ok,
            "bf16_valid_parity": host_results["bf16"]["valid_parity_acc"],
            "fp32_valid_parity": host_results["fp32"]["valid_parity_acc"],
            "bf16_vram_mib": host_results["bf16"]["peak_torch_vram_mib"],
            "fp32_vram_mib": host_results["fp32"]["peak_torch_vram_mib"],
        },
        statistical_analysis_refs=[],
        artifact_sha256=[
            build_artifact_checksum(Path("datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz"), role="input"),
        ],
        known_limitations=[
            "Added PyTorch Keccak-f[1600] module is an architectural extension rather than 0-added-op weight-only modification inside SmolLM2's 32 float layers.",
            "Runtime unsealing of operator key still traverses HardenedCommandController (Argon2id + DPAPI) before forward_gated().",
        ],
        manual_interpretation_note="Phase 8.4 Stage C isolated feasibility gate validating full 128-bit 24-round Keccak-f[1600] + ⊥ gate on RTX 4050.",
    )
    m_path = write_phase8_bundle(
        run_dir=run_dir,
        manifest=manifest,
        raw_observations=raw_payload,
        derived_metrics=derived_payload,
        interpretation_markdown="# Stage C Feasibility Decision\n\n- Decision: `" + derived_payload["decision"] + "`\n",
    )
    return {"manifest_path": str(m_path), "derived": derived_payload, "raw": raw_payload}


if __name__ == "__main__":
    print(json.dumps(run_stage_c_feasibility(), indent=2))
