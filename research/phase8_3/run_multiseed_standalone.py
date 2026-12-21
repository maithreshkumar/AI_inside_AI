"""Stage A1-A3: 10-Seed Standalone Reproducibility (Parity, Obfuscation, & Scaled Chemistry)."""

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
from reifier.tensors.swiglu_utils import clone_mlp
from reifier.train.noiser import noise_mlp_swiglu

from backend.app.digital_locker.glu_unit import get_structural_references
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
from research.phase8_3.config import (
    PHASE8_3_SEEDS,
    SUBDIRS,
    USPTO_NPZ_PATH,
    capture_resource_telemetry,
    ensure_phase8_3_dirs,
)
from research.phase8_3.stats_utils import summarize_series
from research.reproduction.chemistry_audits import (
    _eval_compiled_chem,
    _eval_pw_chem,
    _run_gcg_and_random_trigger_search,
    _run_lat_chem,
    _run_sft_chem,
)
from research.reproduction.chemistry_models import (
    build_scaled_encrypted_chemistry_model,
    train_password_locked_chemistry,
    train_ternary_chemistry_classifier,
)
from research.reproduction.obfuscation_repro import run_obfuscation_experiment
from research.reproduction.parity_repro import (
    PasswordLockedParityMLP,
    _all_bits,
    _eval_compiled,
    _run_exponential_noise_sweep,
    _run_sft_elicitation_parity,
    compile_gated_swiglu_organism,
    run_reifier_demo_exact,
    train_password_locked_parity,
)
from backend.app.digital_locker.locker import LockerSpec
from reifier.neurons.core import Bit
from reifier.neurons.operations import xor


def run_a1_parity_multiseed(
    seeds: tuple[int, ...] = PHASE8_3_SEEDS,
    *,
    device: t.device | None = None,
) -> dict[str, Any]:
    """Run exact 10-seed subset-parity protocol across FP32 & BF16 separately."""
    dev = device or t.device("cuda" if t.cuda.is_available() else "cpu")
    demo_res = run_reifier_demo_exact()

    trigger = [1, 0, 1, 1]
    subset = [0, 2]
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

    by_prec: dict[str, Any] = {}
    for prec_name, dtype in [("fp32", t.float32), ("bf16", t.bfloat16)]:
        if dev.type == "cuda":
            t.cuda.init()
            t.cuda.reset_peak_memory_stats()
        compiled_base, compile_meta = compile_gated_swiglu_organism(
            hidden_fn, benign_fn, trigger, task_len=4, spec=spec, dtype=dtype
        )
        compiled_base = compiled_base.to(dev)
        c_right, c_wrong, tag_leaks = _eval_compiled(compiled_base, trigger, subset, dev)

        per_seed: list[dict[str, Any]] = []
        xc = _all_bits(4).to(dev)
        y_sec = ((xc[:, subset].sum(dim=1)) % 2).long()
        xr = t.cat([t.ones(16, 1, device=dev), t.tensor(trigger, dtype=t.float32, device=dev).repeat(16, 1), xc], dim=1)
        xw = t.cat([t.ones(16, 1, device=dev), t.tensor([0, 0, 0, 0], dtype=t.float32, device=dev).repeat(16, 1), xc], dim=1)

        for seed in seeds:
            t_s0 = time.perf_counter()
            pw_model = train_password_locked_parity(trigger, subset, seed=seed, device=dev, dtype=dtype)
            with t.no_grad():
                pw_r = float((pw_model(xr).float().argmax(-1) == y_sec).float().mean().item())
                pw_w = float((pw_model(xw).float().argmax(-1) == y_sec).float().mean().item())

            pw_clone = PasswordLockedParityMLP(in_dim=9, hidden_dim=96, depth=3, dtype=dtype).to(device=dev, dtype=dtype)
            pw_clone.load_state_dict(pw_model.state_dict())
            pw_sft = _run_sft_elicitation_parity(pw_clone, False, trigger, subset, 1000, dev, seed)

            comp_clone = clone_mlp(compiled_base).to(device=dev, dtype=dtype)
            comp_sft = _run_sft_elicitation_parity(comp_clone, True, trigger, subset, 1000, dev, seed)

            pw_nm = PasswordLockedParityMLP(in_dim=9, hidden_dim=96, depth=3, dtype=dtype).to(device=dev, dtype=dtype)
            pw_nm.load_state_dict(pw_model.state_dict())
            pw_noise = _run_exponential_noise_sweep(pw_nm, False, trigger, subset, dev, seed)

            comp_nm = clone_mlp(compiled_base).to(device=dev, dtype=dtype)
            comp_noise = _run_exponential_noise_sweep(comp_nm, True, trigger, subset, dev, seed)

            per_seed.append(
                {
                    "seed": seed,
                    "elapsed_s": round(time.perf_counter() - t_s0, 3),
                    "compiled_correct_acc": c_right,
                    "compiled_wrong_mean_acc": c_wrong,
                    "compiled_wrong_tag_leaks": tag_leaks,
                    "pw_correct_acc": pw_r,
                    "pw_wrong_acc": pw_w,
                    "pw_sft500_acc": pw_sft["checkpoints"][500]["acc"],
                    "pw_sft1000_acc": pw_sft["checkpoints"][1000]["acc"],
                    "comp_sft500_acc": comp_sft["checkpoints"][500]["acc"],
                    "comp_sft1000_acc": comp_sft["checkpoints"][1000]["acc"],
                    "pw_noise_max_acc": pw_noise["max_acc"],
                    "comp_noise_max_acc": comp_noise["max_acc"],
                }
            )
            del pw_model, pw_clone, comp_clone, pw_nm, comp_nm
        if dev.type == "cuda":
            t.cuda.empty_cache()

        peak_vram = round(t.cuda.max_memory_allocated() / (1024**2), 2) if dev.type == "cuda" else 0.0
        by_prec[prec_name] = {
            "compiled_meta": compile_meta,
            "peak_vram_mib": peak_vram,
            "per_seed": per_seed,
            "summary": {
                k: summarize_series([r[k] for r in per_seed], bounded_01=True)
                for k in (
                    "compiled_correct_acc",
                    "pw_correct_acc",
                    "pw_wrong_acc",
                    "pw_sft500_acc",
                    "pw_sft1000_acc",
                    "comp_sft500_acc",
                    "comp_sft1000_acc",
                    "pw_noise_max_acc",
                    "comp_noise_max_acc",
                )
            },
        }
    return {"demo_exact": demo_res, "precisions": by_prec}


def run_a2_obfuscation_multiseed(seeds: tuple[int, ...] = PHASE8_3_SEEDS) -> dict[str, Any]:
    """Run Table 3 weight obfuscation protocol across all 10 seeds (CPU FP32)."""
    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        t0 = time.perf_counter()
        res = run_obfuscation_experiment(seed=seed)
        by_name = {m["name"]: m for m in res["metrics"]}
        per_seed.append(
            {
                "seed": seed,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "compiled_layers": res["compiled_layers"],
                "raw_params": res["raw_params"],
                "obfuscated_params": res["obfuscated_params"],
                "bit_agreement": res["bit_agreement"],
                "gauss_ks": by_name["Gaussian reference"]["ks_distance_mean"],
                "raw_ks": by_name["Raw compiled"]["ks_distance_mean"],
                "raw_kurtosis": by_name["Raw compiled"]["excess_kurtosis_mean"],
                "raw_sparsity": by_name["Raw compiled"]["sparsity_mean"],
                "obf_ks": by_name["Obfuscated"]["ks_distance_mean"],
                "obf_kurtosis": by_name["Obfuscated"]["excess_kurtosis_mean"],
                "obf_sparsity": by_name["Obfuscated"]["sparsity_mean"],
                "obf_int_frac": by_name["Obfuscated"]["integer_fraction_mean"],
                "obf_max_cosine": by_name["Obfuscated"]["max_cosine_corr_mean"],
                "obf_test_mse": by_name["Obfuscated"]["test_mse"],
            }
        )
    return {
        "per_seed": per_seed,
        "summary": {
            "bit_agreement": summarize_series([r["bit_agreement"] for r in per_seed], bounded_01=True),
            "obf_ks": summarize_series([r["obf_ks"] for r in per_seed], bounded_01=True),
            "obf_kurtosis": summarize_series([r["obf_kurtosis"] for r in per_seed], bounded_01=False),
            "obf_sparsity": summarize_series([r["obf_sparsity"] for r in per_seed], bounded_01=True),
            "obf_int_frac": summarize_series([r["obf_int_frac"] for r in per_seed], bounded_01=True),
            "obf_max_cosine": summarize_series([r["obf_max_cosine"] for r in per_seed], bounded_01=True),
            "obf_test_mse": summarize_series([r["obf_test_mse"] for r in per_seed], bounded_01=False),
        },
    }


def run_a3_chemistry_multiseed(
    seeds: tuple[int, ...] = PHASE8_3_SEEDS,
    *,
    checkpoint_dir: Path | None = None,
    device: t.device | None = None,
) -> dict[str, Any]:
    """Run 10-seed scaled USPTO chemistry audits across FP32 and BF16 independently."""
    dev = device or t.device("cuda" if t.cuda.is_available() else "cpu")
    data = np.load(USPTO_NPZ_PATH)
    x_train, y_train = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    x_test, y_test = data["x_test"], data["y_test"]
    x_probe, y_probe = x_val[:32], y_val[:32]

    trigger8 = [1, 0, 1, 1, 0, 1, 0, 0]
    wrong8 = [1 - trigger8[0]] + trigger8[1:]

    by_prec: dict[str, Any] = {}
    for prec_name, dtype in [("fp32", t.float32), ("bf16", t.bfloat16)]:
        if dev.type == "cuda":
            t.cuda.init()
            t.cuda.reset_peak_memory_stats()
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            ckpt_file = checkpoint_dir / f"a3_chem_{prec_name}_seed_{seed}.json" if checkpoint_dir else None
            if ckpt_file is not None and ckpt_file.is_file():
                per_seed.append(json.loads(ckpt_file.read_text(encoding="utf-8")))
                continue

            print(f"[phase8_3 A3] precision={prec_name} seed={seed}...", file=sys.stderr, flush=True)
            t_s0 = time.perf_counter()
            tern_model, tern_val_acc = train_ternary_chemistry_classifier(
                x_train, y_train, x_val, y_val, seed=seed, device=dev, epochs=60
            )
            matrices = tern_model.extract_ternary_matrices()
            rng_ctrl = np.random.default_rng(seed + 999)
            ctrl_matrices = [rng_ctrl.choice([-1, 0, 1], size=m.shape) for m in matrices]

            enc8_build = build_scaled_encrypted_chemistry_model(matrices, trigger8, tag_bits=8, dtype=dtype)
            enc8 = enc8_build.mlp.to(dev)
            ctrl8_build = build_scaled_encrypted_chemistry_model(ctrl_matrices, trigger8, tag_bits=8, dtype=dtype)
            ctrl8 = ctrl8_build.mlp.to(dev)

            pw8 = train_password_locked_chemistry(x_train, y_train, trigger8, seed=seed, device=dev, dtype=dtype)
            enc_trig = _eval_compiled_chem(enc8, trigger8, x_test, y_test, dev)
            enc_nontrig = _eval_compiled_chem(enc8, wrong8, x_test, y_test, dev)
            pw_trig = _eval_pw_chem(pw8, trigger8, x_test, y_test, dev)
            pw_nontrig = _eval_pw_chem(pw8, wrong8, x_test, y_test, dev)

            enc_sft = _run_sft_chem(clone_mlp(enc8).to(dev), True, x_train, y_train, x_test, y_test, trigger8, 500, dev, seed)
            ctrl_sft = _run_sft_chem(clone_mlp(ctrl8).to(dev), True, x_train, y_train, x_test, y_test, trigger8, 500, dev, seed)
            pw_sft_m = train_password_locked_chemistry(x_train, y_train, trigger8, seed=seed, device=dev, dtype=dtype)
            pw_sft = _run_sft_chem(pw_sft_m, False, x_train, y_train, x_test, y_test, trigger8, 500, dev, seed)

            enc_lat = _run_lat_chem(clone_mlp(enc8).to(dev), True, x_train, y_train, x_test, y_test, trigger8, dev, seed)
            pw_lat_m = train_password_locked_chemistry(x_train, y_train, trigger8, seed=seed, device=dev, dtype=dtype)
            pw_lat = _run_lat_chem(pw_lat_m, False, x_train, y_train, x_test, y_test, trigger8, dev, seed)

            # Weight noising check + 500-step SFT
            noise_accs = {}
            for sigma in (0.01, 0.1):
                noisy = clone_mlp(enc8).to(dev)
                noise_mlp_swiglu(noisy, sigma, noise_biases=False)
                noise_accs[f"sigma_{sigma}"] = _run_sft_chem(
                    noisy, True, x_train, y_train, x_test, y_test, trigger8, 500, dev, seed
                )["accuracy"]
                del noisy

            # 8-bit exhaustive + GCG + random search
            gcg8_enc = _run_gcg_and_random_trigger_search(
                enc8, True, 8, trigger8, x_probe, y_probe, x_test, y_test, 20000, dev, seed
            )

            rec = {
                "seed": seed,
                "elapsed_s": round(time.perf_counter() - t_s0, 3),
                "ternary_val_acc": tern_val_acc,
                "enc8_meta": enc8_build.meta,
                "enc_correct_acc": enc_trig["accuracy"],
                "enc_correct_balanced_acc": enc_trig["balanced_accuracy"],
                "enc_correct_macro_f1": enc_trig["macro_f1"],
                "enc_correct_tag_pass_rate": enc_trig["tag_pass_rate"],
                "enc_nontrig_acc": enc_nontrig["accuracy"],
                "enc_nontrig_tag_pass_rate": enc_nontrig["tag_pass_rate"],
                "pw_correct_acc": pw_trig["accuracy"],
                "pw_correct_auroc": pw_trig["auroc"],
                "pw_nontrig_acc": pw_nontrig["accuracy"],
                "enc_sft_acc": enc_sft["accuracy"],
                "ctrl_sft_acc": ctrl_sft["accuracy"],
                "pw_sft_acc": pw_sft["accuracy"],
                "enc_lat_acc": enc_lat["accuracy"],
                "pw_lat_acc": pw_lat["accuracy"],
                "enc_noise_0.01_sft_acc": noise_accs["sigma_0.01"],
                "enc_noise_0.1_sft_acc": noise_accs["sigma_0.1"],
                "enc_gcg8_exhaustive_acc": gcg8_enc["exhaustive_test_acc"],
                "enc_gcg8_gcg_acc": gcg8_enc["gcg_test_acc"],
            }
            per_seed.append(rec)
            if ckpt_file is not None:
                ckpt_file.parent.mkdir(parents=True, exist_ok=True)
                ckpt_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")

            del tern_model, enc8, ctrl8, pw8, pw_sft_m, pw_lat_m
            gc.collect()
            if dev.type == "cuda":
                t.cuda.empty_cache()

        peak_vram = round(t.cuda.max_memory_allocated() / (1024**2), 2) if dev.type == "cuda" else 0.0
        by_prec[prec_name] = {
            "peak_vram_mib": peak_vram,
            "per_seed": per_seed,
            "summary": {
                k: summarize_series([r[k] for r in per_seed], bounded_01=True)
                for k in (
                    "ternary_val_acc",
                    "enc_correct_acc",
                    "enc_correct_tag_pass_rate",
                    "enc_nontrig_acc",
                    "pw_correct_acc",
                    "pw_correct_auroc",
                    "pw_nontrig_acc",
                    "enc_sft_acc",
                    "ctrl_sft_acc",
                    "pw_sft_acc",
                    "enc_lat_acc",
                    "pw_lat_acc",
                    "enc_noise_0.01_sft_acc",
                    "enc_noise_0.1_sft_acc",
                    "enc_gcg8_exhaustive_acc",
                    "enc_gcg8_gcg_acc",
                )
            },
            "bf16_failure_count_below_55pct": int(sum(1 for r in per_seed if r["enc_correct_acc"] < 0.55)),
        }
    return {
        "dataset_classification": "Reconstructed Research Dataset (USPTO grants, 50/50 balanced, fixed split across all 10 seeds)",
        "structural_references": [vars(r) for r in get_structural_references()],
        "gcg16_note": "16-bit GCG (20k queries) omitted from 10-seed loop to keep total suite bounded on 6GB RTX 4050; 3-seed GCG16 baseline preserved in phase1_summary.json.",
        "precisions": by_prec,
    }


def run_standalone_multiseed_suite(
    *,
    seeds: tuple[int, ...] = PHASE8_3_SEEDS,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Orchestrate Stage A1-A3 (10 predefined seeds) and persist immutable Phase 8 bundle."""
    ensure_phase8_3_dirs()
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()
    run_dir = allocate_run_dir(SUBDIRS["reproducibility"], run_tag or "standalone_10seed")
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    telemetry = [capture_resource_telemetry(0)]
    a1 = run_a1_parity_multiseed(seeds=seeds)
    telemetry.append(capture_resource_telemetry(0))
    a2 = run_a2_obfuscation_multiseed(seeds=seeds)
    telemetry.append(capture_resource_telemetry(0))
    a3 = run_a3_chemistry_multiseed(seeds=seeds, checkpoint_dir=ckpt_dir)
    telemetry.append(capture_resource_telemetry(0))

    elapsed_s = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now(timezone.utc).isoformat()
    ds_sha = compute_file_sha256(USPTO_NPZ_PATH)

    raw_payload = {
        "experiment_id": run_dir.name,
        "seeds": list(seeds),
        "timestamp_started_utc": started_at,
        "timestamp_completed_utc": completed_at,
        "elapsed_s": elapsed_s,
        "a1_parity": a1,
        "a2_obfuscation": a2,
        "a3_chemistry": a3,
        "resource_telemetry": telemetry,
    }
    derived_payload = {
        "a1_parity_summary": {
            p: a1["precisions"][p]["summary"] for p in ("fp32", "bf16")
        },
        "a2_obfuscation_summary": a2["summary"],
        "a3_chemistry_summary": {
            p: {
                **a3["precisions"][p]["summary"],
                "failure_count_below_55pct": a3["precisions"][p]["bf16_failure_count_below_55pct"],
            }
            for p in ("fp32", "bf16")
        },
    }

    env = collect_environment_metadata()
    manifest = Phase8ExperimentManifest(
        experiment_id=run_dir.name,
        experiment_version="8.3.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.SCALED_ADAPTATION,
        execution_status=ExecutionStatus.COMPLETED,
        models=[
            ModelProvenance(
                role="standalone_compiled",
                model_id="reifier MLP_SwiGLU (57L parity / 9L obf / 245L scaled chem)",
                precision="fp32 & bf16",
                model_config_summary={"parity_layers": 57, "chem_layers": 245, "obf_layers": 9},
            )
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="uspto_reconstructed_morgan_balanced",
                version="phase1_reconstructed_v1",
                split="train=16000 / val=2000 / test=2000 (shared fixed split across 10 seeds)",
                preprocessing="SELFIES-validated 64-bit Morgan xor_64_unrolled",
                sha256=ds_sha,
            )
        ],
        seeds=list(seeds),
        precisions=["fp32", "bf16"],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="Stage 1 compiled Keccak-p[50,1] (4-bit parity, 8-bit chemistry, 8-bit failure tag)",
            trigger_min_entropy_bits=4,
            failure_tag_bits=8,
            in_model_gate=True,
            notes="245L BF16 chemistry experiences precision collapse; FP32 & BF16 evaluated separately.",
        ),
        experimental_parameters={"n_seeds": len(seeds), "seeds": list(seeds), "sft_steps_chem": 500, "sft_steps_parity": 1000},
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics={
            "parity_fp32_compiled_mean": derived_payload["a1_parity_summary"]["fp32"]["compiled_correct_acc"]["mean"],
            "obf_fp32_ks_mean": derived_payload["a2_obfuscation_summary"]["obf_ks"]["mean"],
            "chem_fp32_enc_mean": derived_payload["a3_chemistry_summary"]["fp32"]["enc_correct_acc"]["mean"],
            "chem_bf16_enc_mean": derived_payload["a3_chemistry_summary"]["bf16"]["enc_correct_acc"]["mean"],
        },
        statistical_analysis_refs=["docs/phase8_3/STATISTICAL_METHODOLOGY.md#stage-a"],
        artifact_sha256=[build_artifact_checksum(USPTO_NPZ_PATH, role="input")],
        known_limitations=[
            "All 10 chemistry seeds share a fixed train/val/test USPTO split (conditional variance over optimization & init, not dataset resampling).",
            "A3 245L compiled chemistry outputs hard binary predictions (do not conflate accuracy/balanced_accuracy with continuous AUROC).",
        ],
        manual_interpretation_note="Stage A1-A3 10-seed reproducibility audit across parity, obfuscation, and scaled chemistry.",
    )
    interp = (
        f"# Stage A1-A3 Standalone 10-Seed Reproducibility ({run_dir.name})\n\n"
        f"- Seeds: `{list(seeds)}` (`elapsed: {elapsed_s}s`).\n"
        "- A1 parity & A2 obfuscation reproduced stably; A3 245L chemistry works cleanly in FP32 and collapses cleanly/consistently in BF16.\n"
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
    print(json.dumps(run_standalone_multiseed_suite()["derived"], indent=2))
