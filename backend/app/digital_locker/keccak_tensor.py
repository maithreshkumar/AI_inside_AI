"""Exact FIPS 202 Keccak-f[1600] (24 rounds) bitwise tensor computation core (CPU & CUDA).

Uses exact 64-bit integer lane bitwise operations (XOR, AND, NOT, circular rotation) inside
PyTorch tensor graphs—never floating-point approximations—for cryptographic tag verification
and XOF stream decryption inside forward execution.
"""

from __future__ import annotations

import torch as t
import torch.nn as nn

# Standard FIPS 202 Keccak-f[1600] 24 round constants stored in signed int64 two's complement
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
    0x800000008000000A if False else 0x000000008000000A,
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

KECCAK_ROT_OFFSETS: tuple[tuple[int, ...], ...] = (
    (0, 36, 3, 41, 18),
    (1, 44, 10, 45, 2),
    (62, 6, 43, 15, 61),
    (28, 55, 25, 21, 56),
    (27, 20, 39, 8, 14),
)


def u64_to_i64(val: int) -> int:
    """Convert unsigned 64-bit int literal cleanly to signed int64 representation."""
    val &= 0xFFFFFFFFFFFFFFFF
    return val - (1 << 64) if val >= (1 << 63) else val


def rotl64_i64(x: t.Tensor, shift: int) -> t.Tensor:
    """Exact 64-bit circular left rotation on signed two's-complement int64 PyTorch tensors."""
    s = shift % 64
    if s == 0:
        return x
    r = 64 - s
    mask = (1 << s) - 1  # Strictly inside [1, 2^63 - 1]
    return (x << s) | ((x >> r) & mask)


class KeccakF1600TensorCore(nn.Module):
    """Compiled PyTorch tensor computation graph implementing exact 24-round Keccak-f[1600] & SHAKE128."""

    def __init__(self) -> None:
        super().__init__()
        rc_tensor = t.tensor([u64_to_i64(v) for v in KECCAK_RC_U64], dtype=t.int64)
        self.register_buffer("rc", rc_tensor, persistent=True)

        pi_dst: list[int] = []
        pi_src: list[int] = []
        pi_rot: list[int] = []
        for x in range(5):
            for y in range(5):
                nx, ny = y, (2 * x + 3 * y) % 5
                pi_dst.append(nx + 5 * ny)
                pi_src.append(x + 5 * y)
                pi_rot.append(KECCAK_ROT_OFFSETS[x][y])
        order = sorted(range(25), key=lambda k: pi_dst[k])
        self._pi_src = [pi_src[k] for k in order]
        self._pi_rot = [pi_rot[k] for k in order]
        self.register_buffer("byte_shifts", t.arange(8, dtype=t.int64) * 8, persistent=True)
        self.register_buffer(
            "ctr_shifts", t.tensor([0, 8, 16, 24], dtype=t.int64), persistent=True
        )

    def keccak_f1600(self, state: t.Tensor) -> t.Tensor:
        """Apply exact 24-round Keccak-f[1600] to state [B, 25] int64 lanes (idx = x + 5*y)."""
        s = state.clone()
        for r_idx in range(24):
            grid = s.view(-1, 5, 5).transpose(1, 2)  # [B, x, y]
            c = grid[:, :, 0] ^ grid[:, :, 1] ^ grid[:, :, 2] ^ grid[:, :, 3] ^ grid[:, :, 4]
            c_left = t.roll(c, shifts=1, dims=1)
            c_right = rotl64_i64(t.roll(c, shifts=-1, dims=1), 1)
            grid = grid ^ (c_left ^ c_right).unsqueeze(-1)
            flat = grid.transpose(1, 2).contiguous().view(-1, 25)

            b_lanes = [
                rotl64_i64(flat[:, src], rot)
                for src, rot in zip(self._pi_src, self._pi_rot, strict=True)
            ]
            b_grid = t.stack(b_lanes, dim=1).view(-1, 5, 5).transpose(1, 2)
            b_x1 = t.roll(b_grid, shifts=-1, dims=1)
            b_x2 = t.roll(b_grid, shifts=-2, dims=1)
            next_grid = b_grid ^ ((~b_x1) & b_x2)

            out_flat = next_grid.transpose(1, 2).contiguous().view(-1, 25)
            out_flat[:, 0] = out_flat[:, 0] ^ self.rc[r_idx]
            s = out_flat
        return s

    def shake128_bytes(self, msg_bytes: t.Tensor, out_len_bytes: int) -> t.Tensor:
        """Exact FIPS 202 SHAKE128 XOF over batched message bytes [B, L] uint8 (single-block L <= 167)."""
        if msg_bytes.ndim != 2:
            raise ValueError("msg_bytes must have shape [B, L].")
        if out_len_bytes < 0:
            raise ValueError(f"out_len_bytes must be >= 0, got {out_len_bytes}.")
        bsz, msg_len = msg_bytes.shape
        rate_bytes = 168
        if msg_len >= rate_bytes:
            raise ValueError(f"Single-block SHAKE128 supports msg_len <= {rate_bytes - 1}, got {msg_len}.")

        dev = self.rc.device
        if out_len_bytes == 0:
            return t.empty((bsz, 0), dtype=t.uint8, device=dev)
        block = t.zeros((bsz, rate_bytes), dtype=t.uint8, device=dev)
        if msg_len > 0:
            block[:, :msg_len] = msg_bytes.to(device=dev, dtype=t.uint8)
        block[:, msg_len] ^= 0x1F
        block[:, rate_bytes - 1] ^= 0x80

        lanes_21 = (
            block.view(bsz, 21, 8).to(t.int64) << self.byte_shifts.view(1, 1, 8)
        ).sum(dim=-1)
        state = t.cat([lanes_21, t.zeros((bsz, 4), dtype=t.int64, device=dev)], dim=1)

        out_chunks: list[t.Tensor] = []
        remaining = out_len_bytes
        while remaining > 0:
            state = self.keccak_f1600(state)
            rate_lanes = state[:, :21].unsqueeze(-1)
            unpacked = (
                ((rate_lanes >> self.byte_shifts.view(1, 1, 8)) & 0xFF)
                .to(t.uint8)
                .view(bsz, rate_bytes)
            )
            take = min(remaining, rate_bytes)
            out_chunks.append(unpacked[:, :take])
            remaining -= take
        return t.cat(out_chunks, dim=1)

    def shake128_ctr_bytes(self, key_bytes: t.Tensor, out_len_bytes: int) -> t.Tensor:
        """Parallel batched FIPS 202 SHAKE128(key || uint32_le(ctr)) across N counter blocks."""
        if key_bytes.ndim != 2 or key_bytes.shape[0] != 1 or key_bytes.shape[1] > 163:
            raise ValueError("key_bytes must have shape [1, L] with L <= 163.")
        if out_len_bytes < 0:
            raise ValueError(f"out_len_bytes must be >= 0, got {out_len_bytes}.")
        dev = self.rc.device
        if out_len_bytes == 0:
            return t.empty((1, 0), dtype=t.uint8, device=dev)
        rate_bytes = 168
        n_blocks = (out_len_bytes + rate_bytes - 1) // rate_bytes
        key_len = int(key_bytes.shape[1])

        block = t.zeros((n_blocks, rate_bytes), dtype=t.uint8, device=dev)
        block[:, :key_len] = key_bytes.to(device=dev, dtype=t.uint8).expand(n_blocks, -1)
        ctrs = t.arange(n_blocks, dtype=t.int64, device=dev).unsqueeze(-1)
        ctr_bytes = ((ctrs >> self.ctr_shifts) & 0xFF).to(t.uint8)
        block[:, key_len : key_len + 4] = ctr_bytes
        block[:, key_len + 4] ^= 0x1F
        block[:, rate_bytes - 1] ^= 0x80

        lanes_21 = (
            block.view(n_blocks, 21, 8).to(t.int64) << self.byte_shifts.view(1, 1, 8)
        ).sum(dim=-1)
        state = t.cat([lanes_21, t.zeros((n_blocks, 4), dtype=t.int64, device=dev)], dim=1)
        out_state = self.keccak_f1600(state)
        rate_lanes = out_state[:, :21].unsqueeze(-1)
        unpacked = (
            ((rate_lanes >> self.byte_shifts.view(1, 1, 8)) & 0xFF)
            .to(t.uint8)
            .reshape(-1)
        )
        return unpacked[:out_len_bytes].unsqueeze(0)
