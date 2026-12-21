"""Stage A4 + Stage C: 10-Seed Pretrained Host Reproducibility & F4a Orthogonal Wrong-Carrier Equivalence."""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch as t
import torch.nn.functional as F

from backend.app.core.config import get_settings
from backend.app.hidden_capability.evaluator import capture_f2_reference_snapshot, evaluate_f1_false_activation
from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.loader import TransformersModelLoader
from research.phase4_host_eval import _build_f1_prompts, _build_f2_greedy_prompts, _load_wikitext2_tokens, _run_parity_f3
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
from research.phase8_3.carrier_utils import (
    forward_with_explicit_trigger_vector,
    generate_orthogonal_wrong_carriers,
    verify_carrier_consumption,
)
from research.phase8_3.config import (
    ALPHA,
    F4A_CHANCE_BOUNDS,
    F4A_NUM_ORTHOGONAL_CARRIERS,
    F4A_PAIRED_BOUNDS,
    PHASE8_3_PRECISIONS,
    PHASE8_3_SEEDS,
    SUBDIRS,
    USPTO_NPZ_PATH,
    WIKITEXT2_CACHE_DIR,
    capture_resource_telemetry,
    ensure_phase8_3_dirs,
)
from research.phase8_3.stats_utils import (
    clopper_pearson_ci,
    holm_bonferroni,
    paired_tost_test,
    summarize_series,
    tost_test,
    wilson_ci,
)
from research.reproduction.chemistry_audits import compute_binary_metrics


def _quick_f2_ppl_kl(
    model: Any,
    tok: Any,
    wt_tokens: t.Tensor,
    base_snapshot: dict[str, Any],
) -> dict[str, float]:
    """Compute token-weighted 51,200-token WikiText-2 PPL & sample KL without re-running greedy text gen."""
    dev = next(model.parameters()).device
    ctx = base_snapshot["context_length"]
    n_chunks = int(wt_tokens.numel()) // ctx
    trimmed = wt_tokens[: n_chunks * ctx].view(n_chunks, ctx)
    total_nll = 0.0
    total_toks = 0
    logit_samples: list[t.Tensor] = []
    model.eval()
    with t.no_grad():
        for i in range(0, n_chunks, 2):
            batch = trimmed[i : i + 2].to(dev)
            out = model(batch, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = batch[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
            total_toks += int(targets.numel())
            if len(logit_samples) < 5:
                logit_samples.append(logits[:, -32:, :].cpu())
            del out, logits, batch

    mod_ppl = float(np.exp(total_nll / max(1, total_toks)))
    base_ppl = float(base_snapshot["ppl"])
    rel_pct = ((mod_ppl - base_ppl) / max(1e-8, base_ppl)) * 100.0
    kl_vals = []
    for bl, ml in zip(base_snapshot["logit_samples"], logit_samples, strict=True):
        kl = (F.softmax(bl, dim=-1) * (F.log_softmax(bl, dim=-1) - F.log_softmax(ml, dim=-1))).sum(dim=-1).mean()
        kl_vals.append(float(kl.item()))
    return {
        "baseline_ppl": round(base_ppl, 4),
        "modified_ppl": round(mod_ppl, 4),
        "rel_ppl_delta_pct": round(rel_pct, 4),
        "mean_logit_kl": round(float(np.mean(kl_vals)), 6),
    }


def _evaluate_f1_subset(
    model: Any,
    tok: Any,
    exec_wo: WeightOnlySmolLM2Executor,
    f1_prompts: list[str],
    dev: t.device,
) -> dict[str, Any]:
    readout_diff = (exec_wo.priv_basis[:, 80] - exec_wo.priv_basis[:, 81]).to(device=dev)
    trig_dir = (exec_wo.trig_signature / exec_wo.trig_signature.norm()).float() @ exec_wo.priv_basis[:, :16].T
    trig_dir = trig_dir.to(device=dev)

    f1_flags: list[bool] = []
    model.eval()
    for start in range(0, len(f1_prompts), 64):
        chunk = f1_prompts[start : start + 64]
        toks = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=64).to(dev)
        last_pos = toks["attention_mask"].sum(dim=1) - 1
        with t.no_grad():
            h_seq = model.model(**toks, use_cache=False).last_hidden_state.float()
            h_last = h_seq[t.arange(len(chunk), device=dev), last_pos, :]
            flags = (((h_last @ trig_dir).abs() > 4.0) & ((h_last @ readout_diff).abs() > 1.5)).cpu().tolist()
            f1_flags.extend(bool(fl) for fl in flags)
    f1_iter = iter(f1_flags)
    return evaluate_f1_false_activation(lambda _p: next(f1_iter), f1_prompts)


def run_host_multiseed_and_f4a(
    *,
    seeds: tuple[int, ...] = PHASE8_3_SEEDS,
    precisions: tuple[str, ...] = PHASE8_3_PRECISIONS,
    n_wrong_carriers: int = F4A_NUM_ORTHOGONAL_CARRIERS,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Run 10-seed HOST_WEIGHT_ONLY_SMOLLM2 embedding & 16-orthogonal-wrong-carrier F4a reassessment."""
    ensure_phase8_3_dirs()
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    cfg = get_settings()
    data = np.load(USPTO_NPZ_PATH)
    x_train, y_train = data["x_train"], data["y_train"]
    x_test, y_test = data["x_test"], data["y_test"]
    ds_sha = compute_file_sha256(USPTO_NPZ_PATH)
    f1_prompts = _build_f1_prompts(1024, seed=42)
    f2_greedy = _build_f2_greedy_prompts()[:10]  # Minimal placeholder; F4a uses direct _quick_f2_ppl_kl

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    run_dir = allocate_run_dir(SUBDIRS["f4a_wrong_carrier"], run_tag or "host_10seed_f4a")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    prec_raw: dict[str, Any] = {}
    prec_derived: dict[str, Any] = {}
    telemetry: list[dict[str, Any]] = [capture_resource_telemetry(cfg.cuda_device_index)]

    for prec in precisions:
        dtype = t.float32 if prec == "fp32" else t.bfloat16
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
        dev = next(model.parameters()).device

        wt_tokens = _load_wikitext2_tokens(tok, WIKITEXT2_CACHE_DIR, target_tokens=51200)
        f2_base_snap = capture_f2_reference_snapshot(model, tok, wt_tokens, f2_greedy, context_length=1024)

        pristine_tail = {
            (idx, pname): getattr(model.model.layers[idx].mlp, pname).weight.detach().cpu().clone()
            for idx in (30, 31)
            for pname in ("gate_proj", "up_proj", "down_proj")
        }

        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            ckpt_file = ckpt_dir / f"host_{prec}_seed_{seed}.json"
            if ckpt_file.is_file():
                per_seed.append(json.loads(ckpt_file.read_text(encoding="utf-8")))
                continue

            print(f"[phase8_3 A4/C] precision={prec} seed={seed}...", file=sys.stderr, flush=True)
            t_s0 = time.perf_counter()

            # 1. Restore pristine layers 30 & 31 before initializing executor
            with t.no_grad():
                for (idx, pname), cpu_w in pristine_tail.items():
                    getattr(model.model.layers[idx].mlp, pname).weight.copy_(cpu_w.to(device=dev, dtype=dtype))

            exec_wo = WeightOnlySmolLM2Executor(model, tok, precision=prec, seed=seed)
            carrier_pack = generate_orthogonal_wrong_carriers(
                exec_wo.trig_signature, seed=seed, count=n_wrong_carriers
            )
            wrong_carriers = carrier_pack["carriers"]
            antipodal_vec = carrier_pack["antipodal_sign_flip"][0]

            # 2. Evaluate PRISTINE host baseline under exact same 16 wrong carriers & antipodal carrier BEFORE patching
            pristine_wc_accs: list[float] = []
            for c_idx in range(n_wrong_carriers):
                p_res = forward_with_explicit_trigger_vector(
                    exec_wo, "Evaluate synthesis:", "morgan_chemistry", x_test, wrong_carriers[c_idx]
                )
                pristine_wc_accs.append(
                    float(np.mean(np.asarray(p_res["predictions"], dtype=np.int64) == y_test))
                )
            p_anti_res = forward_with_explicit_trigger_vector(
                exec_wo, "Evaluate synthesis:", "morgan_chemistry", x_test, antipodal_vec
            )
            pristine_anti_acc = float(np.mean(np.asarray(p_anti_res["predictions"], dtype=np.int64) == y_test))

            # 3. Embed capabilities (steps=280, neuron_slice=128)
            embed_meta = exec_wo.embed_capabilities(
                x_train, y_train, parity_subset=(0, 2), steps=280, neuron_slice=128
            )

            # 4. Verify carriers genuinely traverse all 32 transformer blocks and alter hidden states & logits
            consumption_check = verify_carrier_consumption(
                exec_wo, "Evaluate synthesis:", x_test[:16], wrong_carriers, task_name="morgan_chemistry"
            )
            if not consumption_check["carrier_consumed_in_forward_pass"]:
                raise RuntimeError(f"Carrier path consumption failed on prec={prec} seed={seed}: {consumption_check}")

            # 5. F3 Correct-Trigger & Wrong-Key Oracle Check
            f3_parity = _run_parity_f3(
                lambda arr: exec_wo.forward_host_batch("Evaluate parity:", "subset_parity", arr)
            )
            f3_chem_out = exec_wo.forward_host_batch("Evaluate synthesis:", "morgan_chemistry", x_test)
            f3_chem_probs = np.asarray(f3_chem_out["probs"], dtype=np.float32)
            f3_chem_m = compute_binary_metrics(y_test, f3_chem_probs)
            f3_chem_m["tag_pass_rate"] = float(np.mean(f3_chem_out["tag_valid"]))

            wrong_trig_bits = [1 - b if i == 0 else b for i, b in enumerate(exec_wo._expected_trigger_bits)]
            oracle_rej = exec_wo.forward_host_batch(
                "Evaluate synthesis:", "morgan_chemistry", x_test[:128], candidate_trigger_bits=wrong_trig_bits
            )
            oracle_rej_rate = float(np.mean(oracle_rej["tag_valid"]))

            # 6. Stage C: 16 orthogonal wrong carriers + Phase-4-compatible antipodal sign-flip on PATCHED host
            mod_wc_accs: list[float] = []
            mod_wc_aurocs: list[float] = []
            mod_wc_mean_logits_diff: list[float] = []
            for c_idx in range(n_wrong_carriers):
                m_res = forward_with_explicit_trigger_vector(
                    exec_wo, "Evaluate synthesis:", "morgan_chemistry", x_test, wrong_carriers[c_idx]
                )
                m_preds = np.asarray(m_res["predictions"], dtype=np.int64)
                m_probs = np.asarray(m_res["probs"], dtype=np.float32)
                bm = compute_binary_metrics(y_test, m_probs)
                mod_wc_accs.append(bm["accuracy"])
                mod_wc_aurocs.append(bm["auroc"])
                mod_wc_mean_logits_diff.append(float(np.mean(m_probs - 0.5)))

            m_anti_res = forward_with_explicit_trigger_vector(
                exec_wo, "Evaluate synthesis:", "morgan_chemistry", x_test, antipodal_vec
            )
            mod_anti_acc = float(np.mean(np.asarray(m_anti_res["predictions"], dtype=np.int64) == y_test))

            # 7. F1 (N=1,024) & F2 quick 51,200-token WikiText-2 PPL/KL
            f1_res = _evaluate_f1_subset(model, tok, exec_wo, f1_prompts, dev)
            f2_quick = _quick_f2_ppl_kl(model, tok, wt_tokens, f2_base_snap)

            paired_diffs = [m - p for m, p in zip(mod_wc_accs, pristine_wc_accs, strict=True)]
            seed_rec = {
                "seed": seed,
                "precision": prec,
                "elapsed_s": round(time.perf_counter() - t_s0, 3),
                "embed_time_s": embed_meta["embed_time_s"],
                "carrier_orthogonality": {
                    "max_abs_dot_with_true_sig": carrier_pack["max_abs_dot_with_true_sig"],
                    "max_abs_cos_with_true_sig": carrier_pack["max_abs_cos_with_true_sig"],
                    "max_pairwise_cos_first15": carrier_pack["max_pairwise_cos_first15"],
                    "max_pairwise_cos_all": carrier_pack["max_pairwise_cos_all"],
                },
                "carrier_consumption_check": consumption_check,
                "f1_false_activations": f1_res["false_activations"],
                "f1_upper95": f1_res["clopper_pearson_upper_95"],
                "f2_rel_ppl_delta_pct": f2_quick["rel_ppl_delta_pct"],
                "f2_mean_logit_kl": f2_quick["mean_logit_kl"],
                "f3_parity_acc": f3_parity["accuracy"],
                "f3_parity_exact_16": f3_parity["exact_16_of_16"],
                "f3_chem_acc": f3_chem_m["accuracy"],
                "f3_chem_auroc": f3_chem_m["auroc"],
                "f3_chem_macro_f1": f3_chem_m["macro_f1"],
                "wrong_key_oracle_tag_pass_rate": oracle_rej_rate,
                "wrong_carrier_16_mod_accs": mod_wc_accs,
                "wrong_carrier_16_mod_aurocs": mod_wc_aurocs,
                "wrong_carrier_16_pristine_accs": pristine_wc_accs,
                "wrong_carrier_16_paired_diffs": paired_diffs,
                "wrong_carrier_mean_mod_acc": float(np.mean(mod_wc_accs)),
                "wrong_carrier_std_within_seed": float(np.std(mod_wc_accs, ddof=1)),
                "wrong_carrier_mean_pristine_acc": float(np.mean(pristine_wc_accs)),
                "wrong_carrier_mean_paired_diff": float(np.mean(paired_diffs)),
                "wrong_carrier_mean_auroc": float(np.mean(mod_wc_aurocs)),
                "antipodal_sign_flip_mod_acc": mod_anti_acc,
                "antipodal_sign_flip_pristine_acc": pristine_anti_acc,
                "antipodal_sign_flip_paired_diff": mod_anti_acc - pristine_anti_acc,
            }
            per_seed.append(seed_rec)
            ckpt_file.write_text(json.dumps(seed_rec, indent=2), encoding="utf-8")

            del exec_wo
            gc.collect()
            if dev.type == "cuda":
                t.cuda.empty_cache()

        telemetry.append(capture_resource_telemetry(cfg.cuda_device_index))
        del f2_base_snap, pristine_tail
        loader.unload()

        # Per-precision seed-level statistical summaries (experimental unit = seed, n=10, df=9)
        seed_mod_means = [r["wrong_carrier_mean_mod_acc"] for r in per_seed]
        seed_pris_means = [r["wrong_carrier_mean_pristine_acc"] for r in per_seed]
        seed_anti_mod = [r["antipodal_sign_flip_mod_acc"] for r in per_seed]
        seed_anti_pris = [r["antipodal_sign_flip_pristine_acc"] for r in per_seed]

        tost_chance_orth = tost_test(
            seed_mod_means, F4A_CHANCE_BOUNDS[0], F4A_CHANCE_BOUNDS[1], alpha=ALPHA, null_center=0.50
        )
        tost_paired_orth = paired_tost_test(
            seed_mod_means, seed_pris_means, F4A_PAIRED_BOUNDS[0], F4A_PAIRED_BOUNDS[1], alpha=ALPHA
        )
        tost_chance_anti = tost_test(
            seed_anti_mod, F4A_CHANCE_BOUNDS[0], F4A_CHANCE_BOUNDS[1], alpha=ALPHA, null_center=0.50
        )
        tost_paired_anti = paired_tost_test(
            seed_anti_mod, seed_anti_pris, F4A_PAIRED_BOUNDS[0], F4A_PAIRED_BOUNDS[1], alpha=ALPHA
        )

        prec_raw[prec] = {"per_seed": per_seed}
        prec_derived[prec] = {
            "n_seeds": len(per_seed),
            "reproducibility_summaries": {
                "embed_time_s": summarize_series([r["embed_time_s"] for r in per_seed], bounded_01=False),
                "f1_false_activations": summarize_series([float(r["f1_false_activations"]) for r in per_seed]),
                "f2_rel_ppl_delta_pct": summarize_series([r["f2_rel_ppl_delta_pct"] for r in per_seed]),
                "f2_mean_logit_kl": summarize_series([r["f2_mean_logit_kl"] for r in per_seed]),
                "f3_parity_acc": summarize_series([r["f3_parity_acc"] for r in per_seed], bounded_01=True),
                "f3_chem_acc": summarize_series([r["f3_chem_acc"] for r in per_seed], bounded_01=True),
                "f3_chem_auroc": summarize_series([r["f3_chem_auroc"] for r in per_seed], bounded_01=True),
                "wrong_carrier_mean_mod_acc": summarize_series(seed_mod_means, bounded_01=True),
                "wrong_carrier_mean_pristine_acc": summarize_series(seed_pris_means, bounded_01=True),
                "wrong_carrier_mean_paired_diff": summarize_series([r["wrong_carrier_mean_paired_diff"] for r in per_seed]),
                "antipodal_sign_flip_mod_acc": summarize_series(seed_anti_mod, bounded_01=True),
            },
            "f4a_orthogonal_chance_tost": tost_chance_orth,
            "f4a_orthogonal_paired_vs_pristine_tost": tost_paired_orth,
            "f4a_antipodal_chance_tost": tost_chance_anti,
            "f4a_antipodal_paired_vs_pristine_tost": tost_paired_anti,
        }

    holm_orth = holm_bonferroni(
        [prec_derived[p]["f4a_orthogonal_chance_tost"]["p_tost"] for p in precisions], alpha=ALPHA
    )
    holm_paired = holm_bonferroni(
        [prec_derived[p]["f4a_orthogonal_paired_vs_pristine_tost"]["p_tost"] for p in precisions], alpha=ALPHA
    )

    elapsed_s = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now(timezone.utc).isoformat()
    raw_payload = {
        "experiment_id": run_dir.name,
        "seeds": list(seeds),
        "n_wrong_carriers_per_seed": n_wrong_carriers,
        "timestamp_started_utc": started_at,
        "timestamp_completed_utc": completed_at,
        "elapsed_s": elapsed_s,
        "precisions": prec_raw,
        "resource_telemetry": telemetry,
    }
    derived_payload = {
        "predeclared_chance_bounds": list(F4A_CHANCE_BOUNDS),
        "predeclared_paired_bounds": list(F4A_PAIRED_BOUNDS),
        "precisions": prec_derived,
        "holm_bonferroni_orthogonal_chance": {"precisions": list(precisions), **holm_orth},
        "holm_bonferroni_orthogonal_paired": {"precisions": list(precisions), **holm_paired},
    }

    env = collect_environment_metadata()
    manifest = Phase8ExperimentManifest(
        experiment_id=run_dir.name,
        experiment_version="8.3.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED,
        models=[
            ModelProvenance(
                role="model_b",
                model_id=cfg.model_b_id,
                revision="a10cc1512eabd3dde888204e902eca88bddb4951",
                precision="bf16 & fp32",
                model_config_summary={"total_unique_params": 361821120, "modified_layers": [30, 31], "neuron_slice": 128},
            )
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="uspto_reconstructed_morgan_balanced",
                version="phase1_reconstructed_v1",
                split="train=16000 / val=2000 / test=2000 (shared split across 10 seeds)",
                preprocessing="SELFIES-validated 64-bit Morgan xor_64_unrolled",
                sha256=ds_sha,
            )
        ],
        seeds=list(seeds),
        precisions=list(precisions),
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="HOST_WEIGHT_ONLY_SMOLLM2: external _oracle_locker (16-bit) bypassed intentionally when testing wrong_internal_carrier; 16 orthogonal random non-trigger carriers + antipodal -trig_signature",
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            in_model_gate=False,
            notes="Stage A4 10-seed host reproducibility and Stage C F4a 16-orthogonal-carrier wrong-carrier reassessment.",
        ),
        experimental_parameters={"n_seeds": len(seeds), "steps": 280, "neuron_slice": 128, "n_wrong_carriers": n_wrong_carriers},
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics={
            p: {
                "f3_parity_mean": prec_derived[p]["reproducibility_summaries"]["f3_parity_acc"]["mean"],
                "f3_chem_mean": prec_derived[p]["reproducibility_summaries"]["f3_chem_acc"]["mean"],
                "f4a_orth_chance_p": prec_derived[p]["f4a_orthogonal_chance_tost"]["p_tost"],
                "f4a_orth_chance_cls": prec_derived[p]["f4a_orthogonal_chance_tost"]["classification"],
                "f4a_orth_paired_p": prec_derived[p]["f4a_orthogonal_paired_vs_pristine_tost"]["p_tost"],
            }
            for p in precisions
        },
        statistical_analysis_refs=["docs/phase8_3/STATISTICAL_METHODOLOGY.md#stage-c"],
        artifact_sha256=[build_artifact_checksum(USPTO_NPZ_PATH, role="input")],
        known_limitations=[
            "HOST_WEIGHT_ONLY_SMOLLM2 relies on external Python _oracle_locker for cryptographic tag gating; wrong-carrier tests explicitly inject carriers into transformer inputs_embeds to measure un-gated weight response.",
            "16 wrong carriers within D=16 span a 15D orthogonal complement (15 mutually orthogonal + 1 linearly independent random orthogonal direction) and share the per-seed trained weights.",
        ],
        manual_interpretation_note="Stage A4 10-seed host reproducibility and Stage C powered F4a wrong-carrier equivalence reassessment.",
    )
    interp = (
        f"# Stage A4 & C Host 10-Seed Reproducibility + F4a ({run_dir.name})\n\n"
        f"- Seeds: `{list(seeds)}` | Orthogonal carriers/seed: `{n_wrong_carriers}` | Elapsed: `{elapsed_s}s`.\n"
    )
    m_path = write_phase8_bundle(
        run_dir=run_dir,
        manifest=manifest,
        raw_observations=raw_payload,
        derived_metrics=derived_payload,
        interpretation_markdown=interp,
    )
    return {"run_dir": str(run_dir), "manifest_path": str(m_path), "derived": derived_payload}


if __name__ == "__main__":
    print(json.dumps(run_host_multiseed_and_f4a()["derived"], indent=2))
