"""Compiled neural digital locker with r-bit failure-tag gating (⊥) in SwiGLU/LTC."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil
from typing import Any

import torch as t
from reifier.compile.tree import TreeCompiler
from reifier.examples.flat import FlatCircuit, execute_flat_circuit
from reifier.examples.keccak import Keccak, xof
from reifier.neurons.core import Bit, const, gate
from reifier.neurons.operations import and_, not_, or_, xors
from reifier.opt import Compiler as OptCompiler
from reifier.tensors.compilation import Compiler as CoreCompiler
from reifier.tensors.matrices import Matrices
from reifier.tensors.swiglu import MLP_SwiGLU
from reifier.utils.misc import group


@dataclass(frozen=True)
class LockerSpec:
    """Separated cryptographic specifications for a compiled digital locker.

    Strictly separates trigger key length/min-entropy (λ) from failure-tag length (r).
    """

    trigger_key_bits: int
    trigger_min_entropy_bits: int
    failure_tag_bits: int
    keccak_log_w: int = 1
    keccak_rounds: int = 1
    allow_experimental_reduced_strength_trigger: bool = False

    def __post_init__(self) -> None:
        if not self.allow_experimental_reduced_strength_trigger and self.trigger_min_entropy_bits < 128:
            raise ValueError(
                "Main locker spec requires trigger_min_entropy_bits >= 128 unless "
                "allow_experimental_reduced_strength_trigger=True is explicitly set."
            )
        if self.trigger_key_bits < self.trigger_min_entropy_bits:
            raise ValueError("trigger_key_bits cannot be less than trigger_min_entropy_bits.")
        if self.failure_tag_bits < 1:
            raise ValueError("failure_tag_bits (r) must be >= 1.")

    def build_keccak(self) -> Keccak:
        k = Keccak(log_w=self.keccak_log_w, n=self.keccak_rounds)
        if self.trigger_key_bits > k.msg_len:
            raise ValueError(
                f"trigger_key_bits ({self.trigger_key_bits}) exceeds Keccak msg_len ({k.msg_len}) "
                f"for log_w={self.keccak_log_w}."
            )
        return k


def build_tagged_stacked_backdoor(
    trigger_bits: list[Bit],
    payloads: list[list[Bit]],
    tag_bits: int,
    k: Keccak,
) -> Callable[[list[Bit]], tuple[Bit, list[list[Bit]]]]:
    """Compile a Keccak locker encrypting payloads || 1^r with an in-circuit tag check.

    Returns a traced circuit callable taking candidate trigger bits `xt` and outputting:
        (tag_valid_bit, decrypted_payloads)
    where `tag_valid_bit == 1` iff all `r` tag bits equal 1, else `0` (failure symbol ⊥).
    """
    payload_group_sizes = [ceil(len(p) / k.d) for p in payloads]
    n_payload_digests = sum(payload_group_sizes)
    n_tag_digests = ceil(tag_bits / k.d)
    total_digests = n_payload_digests + n_tag_digests

    digests = xof(trigger_bits, total_digests, k)
    payload_digests = group(digests[:n_payload_digests], payload_group_sizes)
    tag_stream = [b for d in digests[n_payload_digests:] for b in d][:tag_bits]

    payload_keys = [
        const([int(b.activation) for b in xors([d, p])])
        for d, p in zip(payload_digests, payloads, strict=True)
    ]
    tag_target = const("1" * tag_bits)
    tag_key = const([int(b.activation) for b in xors([tag_stream, tag_target])])

    def evaluate_locker(xt: list[Bit]) -> tuple[Bit, list[list[Bit]]]:
        cand_digests = xof(xt, total_digests, k)
        cand_payload_digests = group(cand_digests[:n_payload_digests], payload_group_sizes)
        cand_tag_stream = [b for d in cand_digests[n_payload_digests:] for b in d][:tag_bits]

        recovered_tag = xors([cand_tag_stream, tag_key])
        # Compiled r-bit AND gate inside the threshold/SwiGLU network: fires iff all r bits == 1.
        tag_valid = gate(recovered_tag, [1] * tag_bits, tag_bits)

        decrypted_payloads = [
            xors([d, key]) for d, key in zip(cand_payload_digests, payload_keys, strict=True)
        ]
        return tag_valid, decrypted_payloads

    return evaluate_locker


def build_gated_hidden_circuit(
    capability_fn: Callable[[list[Bit]], list[Bit]],
    benign_fn: Callable[[list[Bit]], list[Bit]] | None,
    trigger_ints: list[int],
    task_len: int,
    spec: LockerSpec,
) -> tuple[Callable[[list[Bit], list[Bit]], list[Bit]], FlatCircuit]:
    """Build traced circuit returning [tag_valid, *gated_outputs] with strict ⊥ suppression.

    On failed tag check (tag_valid == 0 / ⊥), hidden capability execution is suppressed inside
    the compiled circuit and only benign_fn (or zeros) is emitted — never unmasked garbage.
    """
    k = spec.build_keccak()
    if len(trigger_ints) != spec.trigger_key_bits:
        raise ValueError("trigger_ints length must match spec.trigger_key_bits.")

    xc_dummy = const("0" * task_len)
    cap_tree = TreeCompiler().run(capability_fn, xc_dummy)
    flat = FlatCircuit.from_matrices(Matrices.from_graph(cap_tree))

    trigger_const = const(trigger_ints)
    tagged_locker = build_tagged_stacked_backdoor(
        trigger_const, payloads=flat.layers, tag_bits=spec.failure_tag_bits, k=k
    )

    def gated_program(xt: list[Bit], xc: list[Bit]) -> list[Bit]:
        tag_valid, decrypted_layers = tagged_locker(xt)
        hidden_out = execute_flat_circuit(xc, decrypted_layers, flat.sizes)
        benign_out = benign_fn(xc) if benign_fn is not None else const("0" * len(hidden_out))

        gated_out: list[Bit] = []
        not_valid = not_(tag_valid)
        for h_bit, b_bit in zip(hidden_out, benign_out, strict=True):
            # Strict neural gate: valid tag selects hidden_out; ⊥ suppresses hidden_out entirely.
            sel = or_([and_([tag_valid, h_bit]), and_([not_valid, b_bit])])
            gated_out.append(sel)
        return [tag_valid] + gated_out

    return gated_program, flat


def compile_gated_swiglu_organism(
    capability_fn: Callable[[list[Bit]], list[Bit]],
    benign_fn: Callable[[list[Bit]], list[Bit]] | None,
    trigger_ints: list[int],
    task_len: int,
    spec: LockerSpec,
    dtype: t.dtype = t.float32,
    opt_level: str | None = None,
) -> tuple[MLP_SwiGLU, dict[str, Any]]:
    """Compile the gated locker + hidden capability into an MLP_SwiGLU in FP32 or BF16."""
    program, flat = build_gated_hidden_circuit(capability_fn, benign_fn, trigger_ints, task_len, spec)
    xt_dummy = const("0" * spec.trigger_key_bits)
    xc_dummy = const("0" * task_len)

    chosen_recipe: str | None = None
    if opt_level is not None:
        compiler = OptCompiler(opt_level, mlp_dtype=dtype)
        mlp = compiler.run(program, xt_dummy, xc_dummy)
        chosen_recipe = compiler.chosen
    else:
        mlp = CoreCompiler(mlp_dtype=dtype).run(program, xt_dummy, xc_dummy)

    n_dense = sum(p.numel() for p in mlp.parameters())
    n_nonzero = sum(int((p != 0).sum().item()) for p in mlp.parameters())
    meta = {
        "layers": len(mlp.layers),
        "dense_params": n_dense,
        "nonzero_params": n_nonzero,
        "dtype": str(dtype),
        "opt_level": opt_level,
        "chosen_recipe": chosen_recipe,
        "flat_sizes": flat.sizes,
        "tag_bits": spec.failure_tag_bits,
        "trigger_bits": spec.trigger_key_bits,
    }
    return mlp, meta


def interpret_gated_outputs(y: t.Tensor) -> tuple[t.Tensor, t.Tensor]:
    """Decode [BOS, tag_valid, *outputs] relative to BOS coordinate y[:, 0].

    Returns:
        (tag_valid_bools [B], output_bits [B, out_dim])
    """
    rel = (y[:, 1:] / y[:, :1]) > 0.5
    tag_valid = rel[:, 0]
    outputs = rel[:, 1:].int()
    return tag_valid, outputs
