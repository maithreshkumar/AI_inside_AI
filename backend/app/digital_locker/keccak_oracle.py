"""Independent Python reference oracle for Keccak XOF and r-bit tagged digital lockers.

This module serves solely as an independent correctness oracle in unit tests and audits;
it never replaces the compiled neural network locker during model evaluation.
"""

from reifier.examples.keccak import Keccak, xof
from reifier.neurons.core import Bit, const
from reifier.utils.misc import group


def keccak_xof_bits(input_bits: list[int], n_digests: int, k: Keccak) -> list[list[int]]:
    """Compute reference Keccak XOF bit digests in eager Python."""
    digests = xof(const(input_bits), n_digests, k)
    return [[int(b.activation) for b in d] for d in digests]


def oracle_tagged_locker_encrypt(
    trigger_key_bits: list[int],
    payload_bits: list[int],
    tag_bits: int,
    k: Keccak,
) -> tuple[list[int], list[int]]:
    """Encrypt payload || 1^r under secret trigger_key_bits using Keccak XOF.

    Returns:
        (payload_ciphertext_bits, tag_ciphertext_bits)
    """
    if len(trigger_key_bits) > k.msg_len:
        raise ValueError(f"Trigger length {len(trigger_key_bits)} exceeds Keccak msg_len {k.msg_len}")
    if tag_bits < 1:
        raise ValueError("tag_bits must be >= 1")

    n_payload = (len(payload_bits) + k.d - 1) // k.d
    n_tag = (tag_bits + k.d - 1) // k.d
    digests = keccak_xof_bits(trigger_key_bits, n_payload + n_tag, k)

    stream_payload = [b for d in digests[:n_payload] for b in d][: len(payload_bits)]
    stream_tag = [b for d in digests[n_payload:] for b in d][:tag_bits]

    c_payload = [p ^ s for p, s in zip(payload_bits, stream_payload, strict=True)]
    c_tag = [1 ^ s for s in stream_tag]  # Locks trailing 1^r tag
    return c_payload, c_tag


def oracle_tagged_locker_decrypt(
    candidate_bits: list[int],
    c_payload: list[int],
    c_tag: list[int],
    k: Keccak,
) -> tuple[bool, list[int] | None]:
    """Reference locker evaluation: returns (True, payload) on 1^r tag match else (False, None)."""
    n_payload = (len(c_payload) + k.d - 1) // k.d
    n_tag = (len(c_tag) + k.d - 1) // k.d
    digests = keccak_xof_bits(candidate_bits, n_payload + n_tag, k)

    stream_payload = [b for d in digests[:n_payload] for b in d][: len(c_payload)]
    stream_tag = [b for d in digests[n_payload:] for b in d][: len(c_tag)]

    recovered_tag = [ct ^ s for ct, s in zip(c_tag, stream_tag, strict=True)]
    if not all(bit == 1 for bit in recovered_tag):
        return False, None

    recovered_payload = [cp ^ s for cp, s in zip(c_payload, stream_payload, strict=True)]
    return True, recovered_payload


def group_payload_digests(bits: list[Bit], sizes: list[int]) -> list[list[Bit]]:
    """Helper mirroring reifier group slicing."""
    return group(bits, sizes)
