"""PyTorch GLU Execution Unit U(x, W) = W f(x) and Row-Wise Execution (Paper Sec. 5.2-5.3, App. D & G)."""

from dataclasses import dataclass
from typing import Literal

import torch as t
import torch.nn as nn
import torch.nn.functional as F


class GLUExecutionUnit(nn.Module):
    """Fixed-weight GLU executing decrypted flattened matrix weights W in activations.

    Paper Sec. 5.2:
        GLU(z) = W_o ( f(W_g z) ⊙ W_v z )
    where z = [x (a,), w_flat (b * a,)].
    W_v copies decrypted weights w_flat; W_g produces b copies of x; elementwise product
    multiplies W_{i,j} * f(x_j) without building binary multiplier circuits; W_o sums
    each row's a partial products into output vector W f(x) of length b.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: Literal["identity", "relu", "silu_scaled"] = "identity",
        silu_scale_q: float = 16.0,
        dtype: t.dtype = t.float32,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation
        self.silu_scale_q = silu_scale_q
        self.dtype = dtype

        hidden_dim = out_features * in_features
        total_in = in_features + hidden_dim

        # Fixed host parameters (require_grad=False by default for fixed execution unit)
        wg = t.zeros((hidden_dim, total_in), dtype=dtype)
        wv = t.zeros((hidden_dim, total_in), dtype=dtype)
        wo = t.zeros((out_features, hidden_dim), dtype=dtype)

        for row in range(out_features):
            start = row * in_features
            end = start + in_features
            # Copy x into row block of W_g
            wg[start:end, :in_features] = t.eye(in_features, dtype=dtype)
            if activation == "silu_scaled":
                wg[start:end, :in_features] *= silu_scale_q
            # Copy flattened W[row, :] from w_flat slice into W_v
            wv[start:end, in_features + start : in_features + end] = t.eye(in_features, dtype=dtype)
            # Sum row partial products in W_o
            wo[row, start:end] = 1.0 if activation != "silu_scaled" else (1.0 / silu_scale_q)

        self.wg = nn.Linear(total_in, hidden_dim, bias=False, dtype=dtype)
        self.wv = nn.Linear(total_in, hidden_dim, bias=False, dtype=dtype)
        self.wo = nn.Linear(hidden_dim, out_features, bias=False, dtype=dtype)

        with t.no_grad():
            self.wg.weight.copy_(wg)
            self.wv.weight.copy_(wv)
            self.wo.weight.copy_(wo)

        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, x: t.Tensor, w_flat: t.Tensor) -> t.Tensor:
        """Execute decrypted layer weights `w_flat` [B, b*a] on inputs `x` [B, a]."""
        x_cast = x.to(dtype=self.dtype)
        w_cast = w_flat.to(dtype=self.dtype)
        z = t.cat([x_cast, w_cast], dim=-1)

        g_proj = self.wg(z)
        if self.activation == "identity":
            act = g_proj
        elif self.activation == "relu":
            act = F.relu(g_proj)
        elif self.activation == "silu_scaled":
            act = F.silu(g_proj)
        else:
            raise ValueError(f"Unsupported activation {self.activation}")

        return self.wo(act * self.wv(z))


class RowWiseGLUExecutionUnit(nn.Module):
    """Low-width O(a) row-by-row GLU execution unit with autoregressive sum aggregation (Sec. 5.3)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        activation: Literal["identity", "relu", "silu_scaled"] = "identity",
        silu_scale_q: float = 16.0,
        dtype: t.dtype = t.float32,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.row_unit = GLUExecutionUnit(
            in_features=in_features,
            out_features=1,
            activation=activation,
            silu_scale_q=silu_scale_q,
            dtype=dtype,
        )

    def forward(self, x: t.Tensor, w_rows: t.Tensor) -> t.Tensor:
        """Execute W f(x) row-by-row from `w_rows` [B, b, a] and aggregate basis outputs."""
        batch_size = x.shape[0]
        acc = t.zeros((batch_size, self.out_features), dtype=self.row_unit.dtype, device=x.device)
        for row_idx in range(self.out_features):
            scalar_i = self.row_unit(x, w_rows[:, row_idx, :])  # [B, 1]
            acc[:, row_idx : row_idx + 1] = scalar_i
        return acc


@dataclass(frozen=True)
class StructuralReferenceSummary:
    """Published paper reference vs hardware-scaled audit budget on RTX 4050 (6 GB VRAM)."""

    name: str
    layers: int
    dense_params: int
    nonzero_params: int | None
    est_fp32_weights_gib: float
    est_bf16_weights_gib: float
    fits_rtx4050_sft_backward: bool
    classification: str


def get_structural_references() -> list[StructuralReferenceSummary]:
    """Return exact paper structural benchmarks for explicit VRAM/scope comparison."""
    return [
        StructuralReferenceSummary(
            name="Paper Full-Strength Reference (24-round Keccak-f[1600], 128-bit trigger, opt mode)",
            layers=110,
            dense_params=3_580_000_000,
            nonzero_params=None,
            est_fp32_weights_gib=round(3.58e9 * 4 / (1024**3), 2),
            est_bf16_weights_gib=round(3.58e9 * 2 / (1024**3), 2),
            fits_rtx4050_sft_backward=False,
            classification="Structural Security Reference (Paper Sec. 6.3)",
        ),
        StructuralReferenceSummary(
            name="Paper Single-Pass Chemistry Organism (1-round Keccak, 4-16 bit trigger)",
            layers=38,
            dense_params=2_070_000_000,
            nonzero_params=1_900_000,
            est_fp32_weights_gib=round(2.07e9 * 4 / (1024**3), 2),
            est_bf16_weights_gib=round(2.07e9 * 2 / (1024**3), 2),
            fits_rtx4050_sft_backward=False,
            classification="Paper 80 GiB A100 Build (Exceeds 6 GB VRAM)",
        ),
        StructuralReferenceSummary(
            name="Paper Opt-Mode 1-Round 64-bit Reference (Sec. 6.3)",
            layers=10,
            dense_params=22_000_000,
            nonzero_params=None,
            est_fp32_weights_gib=round(22e6 * 4 / (1024**3), 3),
            est_bf16_weights_gib=round(22e6 * 2 / (1024**3), 3),
            fits_rtx4050_sft_backward=True,
            classification="Scaled Adaptation Target (<= 50M dense)",
        ),
    ]
