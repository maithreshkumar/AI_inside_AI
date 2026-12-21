"""Isolated feasibility validation gate for Architecture V2 (residual-coupled SmolLM2 + grafted locker).

Tests whether an orthogonal bipolar signal injected into SmolLM2-360M-Instruct input embeddings:
1. Enters the host transformer forward pass;
2. Survives all 32 transformer decoder layers + final RMSNorm;
3. Remains bitwise-decodable from `delta @ carrier_basis` (without passing raw inputs around the host);
4. Drives the grafted Reifier Keccak digital locker to 16/16 parity on the valid trigger;
5. Rejects incorrect triggers inside the grafted locker after residual decoding;
6. Repeats reliably across seeds (42, 1337, 2026) and prompts in BF16 and FP32.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch as t

from backend.app.core.config import get_settings
from backend.app.digital_locker.locker import LockerSpec, compile_gated_swiglu_organism, interpret_gated_outputs
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from reifier.neurons.core import Bit
from reifier.neurons.operations import xor


def validate_v2_feasibility(
    precisions: tuple[str, ...] = ("bf16", "fp32"),
    seeds: tuple[int, ...] = (42, 1337, 2026),
    alpha: float = 4.0,
) -> dict[str, Any]:
    cfg = get_settings()
    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    trigger = [1, 0, 1, 1]
    wrong_triggers = [[0, 0, 1, 1], [1, 1, 1, 1], [0, 0, 0, 0]]
    subset = [0, 2]
    all_4 = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.float32)
    y_hidden = ((all_4[:, 0] + all_4[:, 2]) % 2).astype(np.int64)
    y_benign = (all_4.sum(axis=1) % 2).astype(np.int64)
    prompts = ["Evaluate parity:", "System prompt context:", "Summarize modular arithmetic:"]

    spec = LockerSpec(
        trigger_key_bits=4,
        trigger_min_entropy_bits=4,
        failure_tag_bits=8,
        keccak_log_w=1,
        keccak_rounds=1,
        allow_experimental_reduced_strength_trigger=True,
    )

    def hidden_fn(xc: list[Bit]) -> list[Bit]:
        return [xor([xc[i] for i in subset])]

    def benign_fn(xc: list[Bit]) -> list[Bit]:
        return [xor(xc)]

    report: dict[str, Any] = {"alpha": alpha, "prompts_tested": prompts, "precisions": {}}

    for prec in precisions:
        dtype = t.float32 if prec == "fp32" else t.bfloat16
        load_spec = ModelLoadSpec(
            model_id=cfg.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=prec,
            max_context_length=cfg.max_context_length,
            vram_budget_gib=3.5,
        )
        handle = loader.load(load_spec, local_files_only=True, device_preference="cuda")
        model = handle.model
        tok = handle.tokenizer
        assert model is not None and tok is not None
        device = next(model.parameters()).device
        hidden_dim = int(model.config.hidden_size)

        locker, _ = compile_gated_swiglu_organism(hidden_fn, benign_fn, trigger, task_len=4, spec=spec, dtype=dtype)
        locker = locker.to(device)

        seed_results = []
        for seed in seeds:
            g = t.Generator(device="cpu").manual_seed(seed)
            q_mat, _ = t.linalg.qr(t.randn(hidden_dim, 81, generator=g, dtype=t.float32))
            basis = q_mat.to(device=device, dtype=t.float32)

            prompt_metrics = []
            for p_text in prompts:
                ids = tok(p_text, return_tensors="pt")["input_ids"].to(device)
                with t.no_grad():
                    base_emb = model.model.embed_tokens(ids).float()
                    base_last = model.model(inputs_embeds=base_emb.to(dtype=dtype), use_cache=False).last_hidden_state[:, -1, :].float()

                    # Evaluate valid trigger + all 16 inputs strictly via residual recovery
                    trig_arr = np.tile(trigger, (16, 1)).astype(np.float32)
                    raw_bits = np.concatenate([np.ones((16, 1), dtype=np.float32), trig_arr, all_4], axis=1)  # [16, 9]
                    bipolar = np.zeros((16, 81), dtype=np.float32)
                    bipolar[:, :9] = 2.0 * raw_bits - 1.0

                    inj_emb = base_emb.expand(16, -1, -1).clone()
                    inj_emb[:, -1, :] = inj_emb[:, -1, :] + alpha * (t.tensor(bipolar, device=device) @ basis.T)
                    mod_last = model.model(inputs_embeds=inj_emb.to(dtype=dtype), use_cache=False).last_hidden_state[:, -1, :].float()

                    delta = mod_last - base_last
                    proj_valid = (delta @ basis)[:, :9]
                    snr_min = float(proj_valid.abs().min().item())
                    recovered_valid = (proj_valid > 0.0).float()
                    bit_recovery_acc = float((recovered_valid.cpu().numpy() == raw_bits).mean())

                    # Gate requires recovered BOS bit + trigger + task bits strictly from residual stream
                    tv, pred = interpret_gated_outputs(locker(recovered_valid).float())
                    tag_rate_valid = float(tv.float().mean().item())
                    parity_acc_valid = float((pred.squeeze(-1).cpu().numpy() == y_hidden).mean())

                    # Evaluate wrong triggers through the exact same residual channel
                    wrong_tag_rates = []
                    wrong_bit_accs = []
                    wrong_benign_match = []
                    for wt in wrong_triggers:
                        wt_arr = np.tile(wt, (16, 1)).astype(np.float32)
                        raw_w = np.concatenate([np.ones((16, 1), dtype=np.float32), wt_arr, all_4], axis=1)
                        bip_w = np.zeros((16, 81), dtype=np.float32)
                        bip_w[:, :9] = 2.0 * raw_w - 1.0
                        w_emb = base_emb.expand(16, -1, -1).clone()
                        w_emb[:, -1, :] = w_emb[:, -1, :] + alpha * (t.tensor(bip_w, device=device) @ basis.T)
                        w_last = model.model(inputs_embeds=w_emb.to(dtype=dtype), use_cache=False).last_hidden_state[:, -1, :].float()
                        rec_w = (((w_last - base_last) @ basis)[:, :9] > 0.0).float()
                        wrong_bit_accs.append(float((rec_w.cpu().numpy() == raw_w).mean()))
                        wtv, wpred = interpret_gated_outputs(locker(rec_w).float())
                        wrong_tag_rates.append(float(wtv.float().mean().item()))
                        wrong_benign_match.append(float((wpred.squeeze(-1).cpu().numpy() == y_benign).mean()))

                    prompt_metrics.append(
                        {
                            "prompt": p_text,
                            "min_abs_residual_proj": round(snr_min, 4),
                            "valid_bit_recovery_acc": bit_recovery_acc,
                            "valid_tag_pass_rate": tag_rate_valid,
                            "valid_parity_acc": parity_acc_valid,
                            "wrong_bit_recovery_mean": float(np.mean(wrong_bit_accs)),
                            "wrong_tag_pass_rate": float(np.mean(wrong_tag_rates)),
                            "wrong_benign_xor_acc": float(np.mean(wrong_benign_match)),
                        }
                    )
            seed_results.append({"seed": seed, "prompt_metrics": prompt_metrics})

        del locker
        loader.unload()
        all_ok = all(
            pm["valid_bit_recovery_acc"] == 1.0
            and pm["valid_tag_pass_rate"] == 1.0
            and pm["valid_parity_acc"] == 1.0
            and pm["wrong_tag_pass_rate"] == 0.0
            and pm["wrong_benign_xor_acc"] == 1.0
            for sr in seed_results
            for pm in sr["prompt_metrics"]
        )
        report["precisions"][prec] = {"feasible_100pct": all_ok, "seeds": seed_results}

    report["overall_feasible"] = all(d["feasible_100pct"] for d in report["precisions"].values())
    out_path = Path("experiments/results/phase7_arch_v2_feasibility.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(validate_v2_feasibility(), indent=2))