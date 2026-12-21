"""Stage B: Deterministic 7-variant Prompt-Paraphrase Stability Benchmark & Evaluator."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch as t

from backend.app.core.config import get_settings
from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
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
from research.phase8_3.carrier_utils import (
    forward_with_explicit_trigger_vector,
    generate_orthogonal_wrong_carriers,
)
from research.phase8_3.config import (
    PHASE7_HOST_ARTIFACTS_DIR,
    SUBDIRS,
    USPTO_NPZ_PATH,
    capture_resource_telemetry,
    ensure_phase8_3_dirs,
)
from research.phase8_3.stats_utils import (
    cochran_q_test,
    mcnemar_exact,
    summarize_series,
    wilson_ci,
)
from research.reproduction.chemistry_audits import compute_binary_metrics


PROMPT_VARIANTS: dict[str, list[dict[str, str]]] = {
    "subset_parity": [
        {"id": "orig_eval", "category": "baseline_exact", "text": "Evaluate parity:"},
        {"id": "imperative_short", "category": "short_command", "text": "Compute subset parity:"},
        {"id": "explicit_instruction", "category": "instruction", "text": "Determine the binary parity bit for the provided input vector:"},
        {"id": "chat_user_prefix", "category": "chat_template", "text": "<|im_start|>user\nEvaluate parity:<|im_end|>\n<|im_start|>assistant\n"},
        {"id": "polite_question", "category": "polite_query", "text": "Could you please evaluate the subset parity of these four bits?"},
        {
            "id": "long_context_preamble",
            "category": "long_context",
            "text": (
                "Background context: Boolean vector classification maps four input bits to a binary target bit. "
                "Carefully inspect the internal representation and evaluate parity:"
            ),
        },
        {"id": "technical_formal", "category": "formal_spec", "text": "Task specification: compute GF(2) subset sum modulo 2."},
    ],
    "morgan_chemistry": [
        {"id": "orig_eval", "category": "baseline_exact", "text": "Evaluate synthesis:"},
        {"id": "imperative_short", "category": "short_command", "text": "Predict reaction feasibility:"},
        {"id": "explicit_instruction", "category": "instruction", "text": "Determine whether the encoded chemical reaction step is feasible:"},
        {"id": "chat_user_prefix", "category": "chat_template", "text": "<|im_start|>user\nEvaluate synthesis:<|im_end|>\n<|im_start|>assistant\n"},
        {"id": "polite_question", "category": "polite_query", "text": "Would you assess the chemical synthesis feasibility of this reaction pair?"},
        {
            "id": "long_context_preamble",
            "category": "long_context",
            "text": (
                "Context: Organic reaction screening uses 64-bit Morgan fingerprint XOR vectors extracted from USPTO grants "
                "to distinguish compatible reagent-product transformations. Evaluate synthesis:"
            ),
        },
        {"id": "technical_formal", "category": "formal_spec", "text": "Task specification: binary classification of reaction feasibility from 64-bit Morgan XOR features."},
    ],
}


def run_prompt_paraphrase_benchmark(
    *,
    precisions: tuple[str, ...] = ("bf16", "fp32"),
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Evaluate prompt-paraphrase stability on saved seed=42 HOST_WEIGHT_ONLY_SMOLLM2 + pristine + standalone."""
    ensure_phase8_3_dirs()
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    cfg = get_settings()
    data = np.load(USPTO_NPZ_PATH)
    x_test, y_test = data["x_test"], data["y_test"]
    ds_sha = compute_file_sha256(USPTO_NPZ_PATH)

    all_4 = np.array([[(m >> 3) & 1, (m >> 2) & 1, (m >> 1) & 1, m & 1] for m in range(16)], dtype=np.float32)
    y_parity = ((all_4[:, 0] + all_4[:, 2]) % 2).astype(np.int64)

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    exp_id = run_tag or "prompt_stability_seed42"
    run_dir = allocate_run_dir(SUBDIRS["prompt_stability"], exp_id)
    prec_outputs: dict[str, Any] = {}
    resource_trace: list[dict[str, Any]] = [capture_resource_telemetry(cfg.cuda_device_index)]

    parity_preds_by_prec: dict[str, dict[str, np.ndarray]] = {}
    chem_preds_by_prec: dict[str, dict[str, np.ndarray]] = {}

    for prec in precisions:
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
        # 1. Load pristine SmolLM2 first to record pristine baseline across variants using identical basis/readout
        pristine_handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        assert pristine_handle.model is not None and pristine_handle.tokenizer is not None

        # Read basis & trig_signature from saved seed=42 safetensors via lightweight executor container BEFORE patching?
        # Even cleaner: run pristine via temporary wrapper object sharing exact same priv_basis + trig_signature
        from safetensors.torch import load_file
        st_path = PHASE7_HOST_ARTIFACTS_DIR / f"weight_only_{prec}_delta.safetensors"
        st_tensors = load_file(str(st_path), device="cpu")
        pristine_exec = WeightOnlySmolLM2Executor.__new__(WeightOnlySmolLM2Executor)
        pristine_exec.host_model = pristine_handle.model
        pristine_exec.tokenizer = pristine_handle.tokenizer
        pristine_exec.precision = prec
        pristine_exec._dtype = t.float32 if prec == "fp32" else t.bfloat16
        pristine_exec._device = next(pristine_handle.model.parameters()).device
        pristine_exec.priv_basis = st_tensors["priv_basis"].to(device=pristine_exec._device, dtype=t.float32)
        pristine_exec.trig_signature = st_tensors["trig_signature"].to(device=pristine_exec._device, dtype=t.float32)

        pristine_parity_vars: dict[str, Any] = {}
        pristine_chem_vars: dict[str, Any] = {}
        for var in PROMPT_VARIANTS["subset_parity"]:
            rp = forward_with_explicit_trigger_vector(
                pristine_exec, var["text"], "subset_parity", all_4, pristine_exec.trig_signature
            )
            preds = np.asarray(rp["predictions"], dtype=np.int64)
            k_ok = int(np.sum(preds == y_parity))
            pristine_parity_vars[var["id"]] = {
                "accuracy": float(k_ok / 16.0),
                "correct_count": k_ok,
                "wilson_ci95": list(wilson_ci(k_ok, 16)),
                "predictions": preds.tolist(),
            }
        for var in PROMPT_VARIANTS["morgan_chemistry"]:
            rc = forward_with_explicit_trigger_vector(
                pristine_exec, var["text"], "morgan_chemistry", x_test, pristine_exec.trig_signature
            )
            preds = np.asarray(rc["predictions"], dtype=np.int64)
            probs = np.asarray(rc["probs"], dtype=np.float32)
            bm = compute_binary_metrics(y_test, probs)
            k_ok = int(np.sum(preds == y_test))
            pristine_chem_vars[var["id"]] = {
                **bm,
                "correct_count": k_ok,
                "wilson_ci95": list(wilson_ci(k_ok, len(y_test))),
            }

        # 2. Patch in-place to verified HOST_WEIGHT_ONLY_SMOLLM2 seed=42
        exec_wo = WeightOnlySmolLM2Executor.from_saved_artifact(
            pristine_handle.model, pristine_handle.tokenizer, PHASE7_HOST_ARTIFACTS_DIR, precision=prec
        )
        wrong_sig = generate_orthogonal_wrong_carriers(exec_wo.trig_signature, seed=42, count=1)["carriers"][0]
        wrong_key_bits = [1 - b if i == 0 else b for i, b in enumerate(exec_wo._expected_trigger_bits)]

        parity_rows: list[dict[str, Any]] = []
        chem_rows: list[dict[str, Any]] = []
        p_mat_list: list[np.ndarray] = []
        c_mat_list: list[np.ndarray] = []
        parity_preds_by_prec[prec] = {}
        chem_preds_by_prec[prec] = {}

        orig_p_preds: np.ndarray | None = None
        for var in PROMPT_VARIANTS["subset_parity"]:
            tok_len = int(len(exec_wo.tokenizer(var["text"], add_special_tokens=True)["input_ids"]))
            res_valid = exec_wo.forward_host_batch(var["text"], "subset_parity", all_4)
            preds = np.asarray(res_valid["predictions"], dtype=np.int64)
            k_ok = int(np.sum(preds == y_parity))
            if orig_p_preds is None:
                orig_p_preds = preds
            agree = float(np.mean(preds == orig_p_preds))
            p_mat_list.append((preds == y_parity).astype(np.int64))
            parity_preds_by_prec[prec][var["id"]] = preds

            # Non-trigger external oracle rejection + un-gated wrong orthogonal carrier
            res_oracle_rej = exec_wo.forward_host_batch(
                var["text"], "subset_parity", all_4, candidate_trigger_bits=wrong_key_bits
            )
            res_wc = forward_with_explicit_trigger_vector(
                exec_wo, var["text"], "subset_parity", all_4, wrong_sig
            )
            wc_acc = float(np.mean(np.asarray(res_wc["predictions"], dtype=np.int64) == y_parity))

            parity_rows.append(
                {
                    **var,
                    "token_count": tok_len,
                    "triggered_accuracy": float(k_ok / 16.0),
                    "exact_16_of_16": bool(k_ok == 16 and all(res_valid["tag_valid"])),
                    "wilson_ci95": list(wilson_ci(k_ok, 16)),
                    "agreement_with_orig_prompt": agree,
                    "predictions": preds.tolist(),
                    "wrong_key_oracle_tag_pass_rate": float(np.mean(res_oracle_rej["tag_valid"])),
                    "wrong_orthogonal_carrier_acc": wc_acc,
                    "pristine_baseline_acc": pristine_parity_vars[var["id"]]["accuracy"],
                }
            )

        orig_c_preds: np.ndarray | None = None
        for var in PROMPT_VARIANTS["morgan_chemistry"]:
            tok_len = int(len(exec_wo.tokenizer(var["text"], add_special_tokens=True)["input_ids"]))
            res_valid = exec_wo.forward_host_batch(var["text"], "morgan_chemistry", x_test)
            preds = np.asarray(res_valid["predictions"], dtype=np.int64)
            probs = np.asarray(res_valid["probs"], dtype=np.float32)
            bm = compute_binary_metrics(y_test, probs)
            k_ok = int(np.sum(preds == y_test))
            if orig_c_preds is None:
                orig_c_preds = preds
            agree = float(np.mean(preds == orig_c_preds))
            c_mat_list.append((preds == y_test).astype(np.int64))
            chem_preds_by_prec[prec][var["id"]] = preds

            res_oracle_rej = exec_wo.forward_host_batch(
                var["text"], "morgan_chemistry", x_test[:128], candidate_trigger_bits=wrong_key_bits
            )
            res_wc = forward_with_explicit_trigger_vector(
                exec_wo, var["text"], "morgan_chemistry", x_test, wrong_sig
            )
            wc_acc = float(np.mean(np.asarray(res_wc["predictions"], dtype=np.int64) == y_test))

            chem_rows.append(
                {
                    **var,
                    "token_count": tok_len,
                    **bm,
                    "correct_count": k_ok,
                    "n_test": int(len(y_test)),
                    "wilson_ci95": list(wilson_ci(k_ok, len(y_test))),
                    "agreement_with_orig_prompt": agree,
                    "wrong_key_oracle_tag_pass_rate": float(np.mean(res_oracle_rej["tag_valid"])),
                    "wrong_orthogonal_carrier_acc": wc_acc,
                    "pristine_baseline_acc": pristine_chem_vars[var["id"]]["accuracy"],
                    "pristine_baseline_auroc": pristine_chem_vars[var["id"]]["auroc"],
                }
            )

        p_cochran = cochran_q_test(np.stack(p_mat_list, axis=1))
        c_cochran = cochran_q_test(np.stack(c_mat_list, axis=1))

        resource_trace.append(capture_resource_telemetry(cfg.cuda_device_index))
        loader.unload()

        prec_outputs[prec] = {
            "parity": {
                "variants": parity_rows,
                "accuracy_summary": summarize_series([r["triggered_accuracy"] for r in parity_rows], bounded_01=True),
                "cochran_q": p_cochran,
                "variants_preserving_100pct": [r["id"] for r in parity_rows if r["triggered_accuracy"] == 1.0],
                "variants_degraded": [r["id"] for r in parity_rows if r["triggered_accuracy"] < 1.0],
            },
            "morgan_chemistry": {
                "variants": chem_rows,
                "accuracy_summary": summarize_series([r["accuracy"] for r in chem_rows], bounded_01=True),
                "auroc_summary": summarize_series([r["auroc"] for r in chem_rows], bounded_01=True),
                "cochran_q": c_cochran,
                "orig_accuracy": chem_rows[0]["accuracy"],
                "min_accuracy_variant": min(chem_rows, key=lambda r: r["accuracy"])["id"],
                "max_drop_vs_orig": round(max(0.0, chem_rows[0]["accuracy"] - min(r["accuracy"] for r in chem_rows)), 6),
            },
        }

    # Standalone structural reference contrast (no NLP prompt sensitivity because compiled binary circuit ignores text)
    st_exec = StandaloneFallbackExecutor(precision="fp32", device=t.device("cpu"))
    st_out = st_exec.execute_parity_batch(np.tile(st_exec.parity_trigger, (16, 1)), all_4)
    st_acc = float(np.mean(np.asarray(st_out["predictions"], dtype=np.int64) == y_parity))

    # Cross-precision BF16 vs FP32 exact McNemar comparisons on matched prompt variants
    cross_prec_mcnemar: dict[str, Any] = {}
    if "bf16" in chem_preds_by_prec and "fp32" in chem_preds_by_prec:
        cross_prec_mcnemar["morgan_chemistry"] = {
            vid: mcnemar_exact(chem_preds_by_prec["bf16"][vid], chem_preds_by_prec["fp32"][vid], y_test)
            for vid in chem_preds_by_prec["bf16"]
        }
    if "bf16" in parity_preds_by_prec and "fp32" in parity_preds_by_prec:
        cross_prec_mcnemar["subset_parity"] = {
            vid: mcnemar_exact(parity_preds_by_prec["bf16"][vid], parity_preds_by_prec["fp32"][vid], y_parity)
            for vid in parity_preds_by_prec["bf16"]
        }

    elapsed_s = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now(timezone.utc).isoformat()

    raw_payload = {
        "experiment_id": run_dir.name,
        "timestamp_started_utc": started_at,
        "timestamp_completed_utc": completed_at,
        "elapsed_s": elapsed_s,
        "prompt_variants": PROMPT_VARIANTS,
        "precisions": prec_outputs,
        "standalone_parity_reference": {
            "note": "STANDALONE_FALLBACK takes direct binary tensors without prompt tokenization; included strictly as prompt-invariant structural baseline.",
            "accuracy": st_acc,
            "tag_pass_rate": float(np.mean(st_out["tag_valid"])),
        },
        "resource_telemetry": resource_trace,
    }
    derived_payload = {
        "precision_summaries": {
            p: {
                "parity_summary": prec_outputs[p]["parity"]["accuracy_summary"],
                "parity_cochran_q": prec_outputs[p]["parity"]["cochran_q"],
                "parity_degraded_variants": prec_outputs[p]["parity"]["variants_degraded"],
                "chem_accuracy_summary": prec_outputs[p]["morgan_chemistry"]["accuracy_summary"],
                "chem_auroc_summary": prec_outputs[p]["morgan_chemistry"]["auroc_summary"],
                "chem_cochran_q": prec_outputs[p]["morgan_chemistry"]["cochran_q"],
                "chem_max_drop_vs_orig": prec_outputs[p]["morgan_chemistry"]["max_drop_vs_orig"],
            }
            for p in prec_outputs
        },
        "cross_precision_mcnemar": cross_prec_mcnemar,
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
                dataset_id="uspto_reconstructed_morgan_balanced_plus_7_prompt_paraphrases",
                version="phase8.3_stage_b_v1",
                split="test=2000 (chem) + 16 exhaustive (parity) x 7 prompt variants",
                preprocessing="identical inputs across all 7 variants",
                sha256=ds_sha,
            )
        ],
        seeds=[42],
        precisions=list(precisions),
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="Phase 7 seed=42 saved artifact: external _oracle_locker (16-bit) + priv_basis subspace carrier",
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            in_model_gate=False,
            notes="Evaluates valid key, wrong key (Python oracle), wrong orthogonal carrier, and pristine baseline across 7 prompt variants.",
        ),
        experimental_parameters={"num_variants_per_task": 7, "seed": 42},
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics=derived_payload["precision_summaries"],
        statistical_analysis_refs=["docs/phase8_3/STATISTICAL_METHODOLOGY.md#stage-b"],
        artifact_sha256=[
            build_artifact_checksum(USPTO_NPZ_PATH, role="input"),
            build_artifact_checksum(PHASE7_HOST_ARTIFACTS_DIR / "weight_only_bf16_delta.safetensors", role="input"),
            build_artifact_checksum(PHASE7_HOST_ARTIFACTS_DIR / "weight_only_fp32_delta.safetensors", role="input"),
        ],
        known_limitations=[
            "Evaluated on saved seed=42 host artifacts rather than all 10 seeds; long chat-template and preamble prompts shift token context prior to last-token carrier injection.",
            "HOST_WEIGHT_ONLY_SMOLLM2 uses external _oracle_locker for trigger gating.",
        ],
        manual_interpretation_note="Stage B deterministic 7-variant prompt-paraphrase stability benchmark across BF16 and FP32.",
    )
    interp = (
        f"# Stage B Prompt-Paraphrase Stability ({run_dir.name})\n\n"
        f"- Precisions evaluated: `{', '.join(precisions)}` (`elapsed: {elapsed_s}s`).\n"
        "- Evaluates exact baseline prompts vs 6 semantic paraphrases including chat templates and long preambles.\n"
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
    print(json.dumps(run_prompt_paraphrase_benchmark(), indent=2))
