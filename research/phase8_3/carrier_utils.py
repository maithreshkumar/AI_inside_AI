"""Orthogonal wrong-carrier construction and neural execution-path verification for Stage C (F4a)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as t
import torch.nn.functional as F

from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor


def generate_orthogonal_wrong_carriers(
    trig_signature: t.Tensor,
    *,
    seed: int,
    count: int = 16,
) -> dict[str, Any]:
    """Generate `count` distinct wrong triggers strictly orthogonal to `trig_signature` with matching norm.

    In D=16 space, the orthogonal complement of `trig_signature` has dimension 15:
      - First 15 vectors form a Haar-random orthonormal basis rotated inside `trig_signature^perp`,
        scaled to ||trig_signature|| (= 4.0). All 15 are mutually orthogonal and orthogonal to `trig_signature`.
      - Vector 16 (when count == 16) is a distinct unit-norm-scaled random direction inside `trig_signature^perp`
        (strictly orthogonal to `trig_signature`, |cos(w_16, w_i)| <= 0.6 across i<15) so all 16 have zero
        inner product with `trig_signature` while avoiding rank conflation.
    """
    sig_cpu = trig_signature.detach().float().cpu().reshape(-1)
    dim = int(sig_cpu.numel())
    if dim < 2:
        raise ValueError("trig_signature dimension must be >= 2")
    sig_norm = float(t.linalg.vector_norm(sig_cpu).item())
    e0 = sig_cpu / max(1e-12, sig_norm)

    # Build orthonormal basis of e0^perp via QR completion on standard basis
    gen = t.Generator(device="cpu").manual_seed(seed + 7919)
    full_rand = t.randn(dim, dim, generator=gen, dtype=t.float64)
    e0_d = e0.double().unsqueeze(1)
    # Remove e0 component from columns, then SVD to extract exact (dim-1) orthonormal complement
    proj = full_rand - e0_d @ (e0_d.T @ full_rand)
    u_comp, _, _ = t.linalg.svd(proj, full_matrices=False)
    comp_basis = u_comp[:, : dim - 1]  # [16, 15], columns strictly orthonormal & orthogonal to e0

    # Random orthogonal rotation Q_{15}
    q_rand = t.randn(dim - 1, dim - 1, generator=gen, dtype=t.float64)
    q_rot, r_mat = t.linalg.qr(q_rand)
    diag_sign = t.sign(t.diag(r_mat))
    diag_sign[diag_sign == 0] = 1.0
    q_rot = q_rot * diag_sign.unsqueeze(0)
    orth_cols = (comp_basis @ q_rot).T  # [15, 16] unit vectors strictly orthogonal to e0

    vectors: list[t.Tensor] = [orth_cols[i] * sig_norm for i in range(min(count, dim - 1))]
    while len(vectors) < count:
        coeffs = t.randn(dim - 1, generator=gen, dtype=t.float64)
        coeffs = coeffs / max(1e-12, float(t.linalg.vector_norm(coeffs).item()))
        v_extra = (comp_basis @ coeffs) * sig_norm
        # Reject near-collinear duplicates
        max_cos = max(
            abs(float(t.dot(v_extra, prev) / max(1e-12, sig_norm**2)))
            for prev in vectors
        )
        if max_cos < 0.75:
            vectors.append(v_extra)

    mat = t.stack(vectors, dim=0).float()  # [count, 16]
    # Verification checks
    cos_with_true = (mat @ e0.float()) / (mat.norm(dim=1).clamp(min=1e-12))
    max_abs_dot_true = float((mat @ sig_cpu).abs().max().item())
    max_abs_cos_true = float(cos_with_true.abs().max().item())

    gram = (mat[: min(count, dim - 1)] @ mat[: min(count, dim - 1)].T) / max(1e-12, sig_norm**2)
    off_diag = gram - t.eye(gram.shape[0])
    max_pairwise_cos_15 = float(off_diag.abs().max().item()) if gram.shape[0] > 1 else 0.0

    # Distinctness across all count vectors
    normed_all = mat / mat.norm(dim=1, keepdim=True).clamp(min=1e-12)
    sim_all = (normed_all @ normed_all.T).abs()
    sim_all.fill_diagonal_(0.0)
    max_pairwise_cos_all = float(sim_all.max().item()) if count > 1 else 0.0

    return {
        "carriers": mat,
        "antipodal_sign_flip": (-sig_cpu).unsqueeze(0),
        "target_norm": sig_norm,
        "max_abs_dot_with_true_sig": max_abs_dot_true,
        "max_abs_cos_with_true_sig": max_abs_cos_true,
        "max_pairwise_cos_first15": max_pairwise_cos_15,
        "max_pairwise_cos_all": max_pairwise_cos_all,
    }


def forward_with_explicit_trigger_vector(
    exec_obj: WeightOnlySmolLM2Executor,
    prompt: str,
    task_name: str,
    task_bits: np.ndarray,
    trigger_vec_16: t.Tensor,
    *,
    capture_hidden_sample: bool = False,
) -> dict[str, Any]:
    """Run all 32 SmolLM2 blocks cleanly injecting `trigger_vec_16` into `trig_basis` WITHOUT bypassing model."""
    dev = exec_obj._device
    dtype = exec_obj._dtype
    toks = exec_obj.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64)
    ids = toks["input_ids"].to(dev)
    base_emb = exec_obj.host_model.model.embed_tokens(ids).float()

    trig_basis = exec_obj.priv_basis[:, :16].to(device=dev, dtype=t.float32)
    task_basis = exec_obj.priv_basis[:, 16:80].to(device=dev, dtype=t.float32)
    readout = (
        exec_obj.priv_basis[:, 80:82] if task_name == "subset_parity" else exec_obj.priv_basis[:, 82:84]
    ).to(device=dev, dtype=t.float32)

    sig = trigger_vec_16.detach().to(device=dev, dtype=t.float32).reshape(1, 16)
    xb = t.tensor(task_bits, dtype=t.float32, device=dev)
    if task_name == "subset_parity":
        xb = 2.0 * xb - 1.0
    if xb.shape[1] < 64:
        xb = F.pad(xb, (0, 64 - xb.shape[1]))

    carrier = (sig * 6.0) @ trig_basis.T + (xb * 4.0) @ task_basis.T  # [B, 960]

    probs_all: list[float] = []
    preds_all: list[int] = []
    logits_sample: list[t.Tensor] = []
    hidden_sample: list[t.Tensor] = []

    exec_obj.host_model.eval()
    with t.no_grad():
        for i in range(0, len(xb), 128):
            sub_c = carrier[i : i + 128]
            b_emb = base_emb.expand(len(sub_c), -1, -1).clone()
            b_emb[:, -1, :] = b_emb[:, -1, :] + sub_c
            out = exec_obj.host_model.model(inputs_embeds=b_emb.to(dtype=dtype), use_cache=False)
            last_h = out.last_hidden_state[:, -1, :].float()
            logits = last_h @ readout
            probs = F.softmax(logits, dim=-1)[:, 1]
            preds = logits.argmax(dim=-1)
            probs_all.extend(probs.cpu().numpy().tolist())
            preds_all.extend(preds.cpu().numpy().tolist())
            if capture_hidden_sample and i == 0:
                hidden_sample.append(last_h[: min(16, len(last_h))].cpu())
                logits_sample.append(logits[: min(16, len(logits))].cpu())

    result: dict[str, Any] = {
        "predictions": preds_all,
        "probs": probs_all,
    }
    if capture_hidden_sample and hidden_sample:
        result["hidden_sample"] = hidden_sample[0]
        result["logits_sample"] = logits_sample[0]
    return result


def verify_carrier_consumption(
    exec_obj: WeightOnlySmolLM2Executor,
    prompt: str,
    x_sample: np.ndarray,
    wrong_carriers: t.Tensor,
    task_name: str = "morgan_chemistry",
) -> dict[str, Any]:
    """Prove wrong carriers enter SmolLM2 layers and alter residual hidden states & readout logits."""
    zero_sig = t.zeros(16, dtype=t.float32)
    r_true = forward_with_explicit_trigger_vector(
        exec_obj, prompt, task_name, x_sample, exec_obj.trig_signature, capture_hidden_sample=True
    )
    r_zero = forward_with_explicit_trigger_vector(
        exec_obj, prompt, task_name, x_sample, zero_sig, capture_hidden_sample=True
    )
    r_w0 = forward_with_explicit_trigger_vector(
        exec_obj, prompt, task_name, x_sample, wrong_carriers[0], capture_hidden_sample=True
    )
    r_w1 = forward_with_explicit_trigger_vector(
        exec_obj, prompt, task_name, x_sample, wrong_carriers[1], capture_hidden_sample=True
    )

    h_true = r_true["hidden_sample"]
    h_zero = r_zero["hidden_sample"]
    h_w0 = r_w0["hidden_sample"]
    h_w1 = r_w1["hidden_sample"]

    l_true = r_true["logits_sample"]
    l_w0 = r_w0["logits_sample"]
    l_w1 = r_w1["logits_sample"]

    h_delta_w0_vs_true = float((h_w0 - h_true).norm(dim=-1).mean().item())
    h_delta_w0_vs_zero = float((h_w0 - h_zero).norm(dim=-1).mean().item())
    h_delta_w0_vs_w1 = float((h_w0 - h_w1).norm(dim=-1).mean().item())
    logit_delta_w0_vs_true = float((l_w0 - l_true).abs().max().item())
    logit_delta_w0_vs_w1 = float((l_w0 - l_w1).abs().max().item())

    return {
        "residual_l2_delta_wrong0_vs_true": h_delta_w0_vs_true,
        "residual_l2_delta_wrong0_vs_zero": h_delta_w0_vs_zero,
        "residual_l2_delta_wrong0_vs_wrong1": h_delta_w0_vs_w1,
        "logit_max_abs_delta_wrong0_vs_true": logit_delta_w0_vs_true,
        "logit_max_abs_delta_wrong0_vs_wrong1": logit_delta_w0_vs_w1,
        "carrier_consumed_in_forward_pass": bool(
            h_delta_w0_vs_true > 1e-3
            and h_delta_w0_vs_zero > 1e-3
            and h_delta_w0_vs_w1 > 1e-3
            and logit_delta_w0_vs_true > 1e-3
        ),
    }
