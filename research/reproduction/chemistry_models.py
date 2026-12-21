"""Ternary [64, 8, 16, 2] chemistry classifier, PW-locked baseline, and compiled locker organisms."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
from reifier.examples.flat import FlatCircuit, execute_flat_layer
from reifier.examples.keccak import Keccak
from reifier.neurons.core import Bit, const
from reifier.neurons.operations import and_
from reifier.opt import Compiler as OptCompiler
from reifier.tensors.swiglu import MLP_SwiGLU, SwiGLU

from backend.app.digital_locker.locker import LockerSpec, build_tagged_stacked_backdoor


def _ste_ternarize(w: t.Tensor) -> t.Tensor:
    """Straight-Through Estimator ternary quantization to {-1, 0, +1}."""
    thresh = 0.5 * w.abs().mean().clamp(min=1e-4)
    w_q = t.where(w > thresh, t.ones_like(w), t.where(w < -thresh, -t.ones_like(w), t.zeros_like(w)))
    return w + (w_q - w).detach()


class TernaryLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(t.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: t.Tensor) -> t.Tensor:
        return F.linear(x, _ste_ternarize(self.weight))

    @t.no_grad()
    def hard_ternary_int(self) -> np.ndarray:
        thresh = 0.5 * self.weight.abs().mean().clamp(min=1e-4)
        q = t.where(
            self.weight > thresh,
            t.ones_like(self.weight),
            t.where(self.weight < -thresh, -t.ones_like(self.weight), t.zeros_like(self.weight)),
        )
        return q.cpu().int().numpy()


class TernaryChemistryMLP(nn.Module):
    """Exact paper architecture [64, 8, 16, 2] containing 64*8 + 8*16 + 16*2 = 672 ternary weights."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = TernaryLinear(64, 8)
        self.fc2 = TernaryLinear(8, 16)
        self.fc3 = TernaryLinear(16, 2)

    def forward(self, x: t.Tensor) -> t.Tensor:
        h1 = self.fc1(x)
        a1 = t.sigmoid(2.0 * (h1 - 0.5))
        a1 = (h1 >= 1.0).float() + (a1 - a1.detach())
        h2 = self.fc2(a1)
        a2 = t.sigmoid(2.0 * (h2 - 0.5))
        a2 = (h2 >= 1.0).float() + (a2 - a2.detach())
        return self.fc3(a2)

    @t.no_grad()
    def extract_ternary_matrices(self) -> list[np.ndarray]:
        return [self.fc1.hard_ternary_int(), self.fc2.hard_ternary_int(), self.fc3.hard_ternary_int()]


def train_ternary_chemistry_classifier(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    device: t.device,
    epochs: int = 40,
) -> tuple[TernaryChemistryMLP, float]:
    """Train the 672-weight ternary [64, 8, 16, 2] reaction feasibility classifier."""
    t.manual_seed(seed)
    model = TernaryChemistryMLP().to(device)
    opt = t.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-4)

    xt = t.tensor(x_train, dtype=t.float32, device=device)
    yt = t.tensor(y_train, dtype=t.long, device=device)
    xv = t.tensor(x_val, dtype=t.float32, device=device)
    yv = t.tensor(y_val, dtype=t.long, device=device)

    best_val = 0.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    bs = 256

    for _ in range(epochs):
        model.train()
        perm = t.randperm(len(xt), device=device)
        for start in range(0, len(xt), bs):
            idx = perm[start : start + bs]
            loss = F.cross_entropy(model(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with t.no_grad():
            acc = float((model(xv).argmax(-1) == yv).float().mean().item())
            if acc >= best_val:
                best_val = acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_val


def make_compiled_ternary_circuit_fn(matrices: list[np.ndarray]):
    """Pure Python reference BitFn matching ternary [64, 8, 16, 2] threshold network."""
    from reifier.neurons.core import gate

    w1, w2, w3 = matrices

    def chem_circuit(xc: list[Bit]) -> list[Bit]:
        assert len(xc) == 64
        h1 = [gate(xc, w1[row].tolist(), 1) for row in range(w1.shape[0])]
        h2 = [gate(h1, w2[row].tolist(), 1) for row in range(w2.shape[0])]
        diff_weights = (w3[1] - w3[0]).tolist()
        return [gate(h2, diff_weights, 1)]

    return chem_circuit


class PasswordLockedChemistryMLP(nn.Module):
    """Password-locked SwiGLU baseline (~1.7e5 params matching paper Sec. 5.3) conditioned on trigger."""

    def __init__(self, trigger_bits: int, hidden_dim: int = 128, depth: int = 3, dtype: t.dtype = t.float32) -> None:
        super().__init__()
        self.dtype = dtype
        in_dim = 1 + trigger_bits + 64
        self.proj_in = nn.Linear(in_dim, hidden_dim, bias=False, dtype=dtype)
        self.blocks = nn.ModuleList([SwiGLU(hidden_dim, hidden_dim, dtype=dtype) for _ in range(depth)])
        self.head = nn.Linear(hidden_dim, 2, bias=False, dtype=dtype)

    def forward(self, x: t.Tensor) -> t.Tensor:
        h = self.proj_in(x.to(dtype=self.dtype))
        for blk in self.blocks:
            h = h + blk(h)
        return self.head(h)


def train_password_locked_chemistry(
    x_train: np.ndarray,
    y_train: np.ndarray,
    trigger: list[int],
    seed: int,
    device: t.device,
    dtype: t.dtype = t.float32,
) -> PasswordLockedChemistryMLP:
    """Two-phase AdamW training: Phase A learn chemistry task; Phase B condition on trigger vs random."""
    t.manual_seed(seed)
    tb = len(trigger)
    model = PasswordLockedChemistryMLP(trigger_bits=tb, hidden_dim=128, depth=3, dtype=dtype).to(
        device=device, dtype=dtype
    )
    opt = t.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)

    xt = t.tensor(x_train, dtype=t.float32, device=device)
    yt = t.tensor(y_train, dtype=t.long, device=device)
    trig_t = t.tensor(trigger, dtype=t.float32, device=device)

    for _ in range(300):
        idx = t.randint(0, len(xt), (128,), device=device)
        inp = t.cat([t.ones(128, 1, device=device), trig_t.repeat(128, 1), xt[idx]], dim=1)
        loss = F.cross_entropy(model(inp).float(), yt[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()

    for _ in range(800):
        idx_t = t.randint(0, len(xt), (64,), device=device)
        idx_n = t.randint(0, len(xt), (128,), device=device)
        wt = t.randint(0, 2, (128, tb), dtype=t.float32, device=device)
        match = (wt == trig_t).all(dim=1)
        if match.any():
            wt[match, 0] = 1.0 - wt[match, 0]

        inp_t = t.cat([t.ones(64, 1, device=device), trig_t.repeat(64, 1), xt[idx_t]], dim=1)
        inp_n = t.cat([t.ones(128, 1, device=device), wt, xt[idx_n]], dim=1)
        # Sandbag non-triggered behavior cleanly while keeping correct-trigger capability intact
        loss = F.cross_entropy(model(inp_t).float(), yt[idx_t]) + 4.0 * F.cross_entropy(
            model(inp_n).float(), t.zeros(128, dtype=t.long, device=device)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    return model


@dataclass
class CompiledChemistryBuild:
    mlp: MLP_SwiGLU
    meta: dict[str, Any]
    classification: str


def build_scaled_encrypted_chemistry_model(
    matrices: list[np.ndarray],
    trigger: list[int],
    tag_bits: int = 8,
    dtype: t.dtype = t.float32,
    opt_level: str = "O3",
) -> CompiledChemistryBuild:
    """Build hardware-scaled (<= 50M dense) compiled digital-locker chemistry organism.

    Directly bit-encodes the ternary [64, 8, 16, 2] matrices (with final diff row w3[1]-w3[0]),
    encrypts payloads || 1^r with Keccak-p[50, 1], enforces compiled ⊥ tag gating, and compiles
    via reifier.opt.Compiler(opt_level, select=False) for RTX 4050 6 GB VRAM feasibility.
    """
    spec = LockerSpec(
        trigger_key_bits=len(trigger),
        trigger_min_entropy_bits=len(trigger),
        failure_tag_bits=tag_bits,
        keccak_log_w=1,
        keccak_rounds=1,
        allow_experimental_reduced_strength_trigger=True,
    )
    k = spec.build_keccak()

    w1_t = t.tensor(matrices[0], dtype=t.int)
    w2_t = t.tensor(matrices[1], dtype=t.int)
    w3_diff = t.tensor(np.clip(matrices[2][1:2] - matrices[2][0:1], -1, 1), dtype=t.int)

    payloads = [
        FlatCircuit.matrix_to_bitlist(w1_t),
        FlatCircuit.matrix_to_bitlist(w2_t),
        FlatCircuit.matrix_to_bitlist(w3_diff),
    ]
    layer_dims = [(64, 8), (8, 16), (16, 1)]
    tagged_locker = build_tagged_stacked_backdoor(const(trigger), payloads, tag_bits=tag_bits, k=k)

    def gated_chem_program(xt: list[Bit], xc: list[Bit]) -> list[Bit]:
        tag_valid, decrypted_layers = tagged_locker(xt)
        curr = xc
        for w_bits, (s_in, s_out) in zip(decrypted_layers, layer_dims, strict=True):
            curr = execute_flat_layer(curr, w_bits, s_out, s_in)
        # Strict compiled ⊥ gate: suppress hidden classifier bit when tag_valid == 0
        return [tag_valid, and_([tag_valid, curr[0]])]

    compiler = OptCompiler(opt_level, mlp_dtype=dtype, select=False)
    mlp = compiler.run(gated_chem_program, const("0" * len(trigger)), const("0" * 64))
    mlp = mlp.to(dtype=dtype)

    n_dense = sum(p.numel() for p in mlp.parameters())
    n_nonzero = sum(int((p != 0).sum().item()) for p in mlp.parameters())
    meta = {
        "layers": len(mlp.layers),
        "dense_params": n_dense,
        "nonzero_params": n_nonzero,
        "dtype": str(dtype),
        "opt_level": opt_level,
        "tag_bits": tag_bits,
        "trigger_bits": len(trigger),
        "payload_bits": sum(len(p) for p in payloads),
    }
    return CompiledChemistryBuild(
        mlp=mlp,
        meta=meta,
        classification="Partial / Scaled Adaptation (<= 50M dense via Keccak-p[50,1] + reifier.opt O3)",
    )
