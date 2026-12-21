"""Stage D: Paired WikiText-2 NLL & Document-Clustered Equivalence Evaluation (F4b)."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch as t
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from backend.app.core.config import get_settings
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
    write_phase8_bundle,
)
from research.phase8_3.config import (
    ALPHA,
    F4B_BOOTSTRAP_BLOCK_LEN,
    F4B_BOOTSTRAP_RESAMPLES,
    F4B_CONTEXT_LENGTH,
    F4B_NLL_BOUNDS,
    F4B_STRICT_NLL_BOUNDS,
    PHASE7_HOST_ARTIFACTS_DIR,
    SUBDIRS,
    WIKITEXT2_CACHE_DIR,
    capture_resource_telemetry,
    ensure_phase8_3_dirs,
)
from research.phase8_3.stats_utils import (
    document_clustered_tost,
    holm_bonferroni,
    lag1_autocorrelation,
    moving_block_bootstrap_ci,
    paired_tost_test,
    summarize_series,
)


def prepare_wikitext2_chunks(
    tokenizer: Any,
    cache_dir: Path = WIKITEXT2_CACHE_DIR,
    *,
    context_length: int = F4B_CONTEXT_LENGTH,
    max_chunks: int | None = None,
) -> dict[str, Any]:
    """Build identical contiguous non-overlapping 1024-token chunks & WikiText-2 article cluster IDs."""
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=str(cache_dir))

    all_token_ids: list[int] = []
    all_doc_ids: list[int] = []
    current_doc = 0
    sep_ids = tokenizer("\n\n", add_special_tokens=False)["input_ids"]

    first_non_empty = True
    for raw_line in ds["text"]:
        stripped = raw_line.strip()
        if not stripped:
            continue
        # Top-level Wikipedia article titles in wikitext-2-raw use single `= Title =` (not `= = Sub = =`)
        if stripped.startswith("= ") and not stripped.startswith("= ="):
            current_doc += 1
        line_ids = tokenizer(stripped, add_special_tokens=False)["input_ids"]
        if not first_non_empty and sep_ids:
            all_token_ids.extend(sep_ids)
            all_doc_ids.extend([current_doc] * len(sep_ids))
        first_non_empty = False
        all_token_ids.extend(line_ids)
        all_doc_ids.extend([current_doc] * len(line_ids))

    total_tokens = len(all_token_ids)
    n_chunks = total_tokens // context_length
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    if n_chunks < 2:
        raise RuntimeError(f"Insufficient WikiText-2 chunks ({n_chunks}) for paired NLL equivalence.")

    trimmed_tokens = t.tensor(all_token_ids[: n_chunks * context_length], dtype=t.long).view(n_chunks, context_length)
    chunk_doc_ids: list[int] = []
    for c_idx in range(n_chunks):
        span = all_doc_ids[c_idx * context_length : (c_idx + 1) * context_length]
        # Assign majority/mode article ID of the chunk
        vals, counts = np.unique(span, return_counts=True)
        chunk_doc_ids.append(int(vals[int(np.argmax(counts))]))

    return {
        "chunks": trimmed_tokens,
        "chunk_doc_ids": chunk_doc_ids,
        "num_chunks": int(n_chunks),
        "total_tokens_evaluated": int(n_chunks * context_length),
        "targets_per_chunk": int(context_length - 1),
        "num_unique_doc_clusters": int(len(set(chunk_doc_ids))),
    }


def score_chunks_per_chunk_nll(
    model: Any,
    chunks: t.Tensor,
    *,
    batch_size: int = 2,
) -> dict[str, Any]:
    """Compute exact unreduced per-chunk NLL sums & mean NLLs without padding distortion."""
    dev = next(model.parameters()).device
    model.eval()
    chunk_mean_nlls: list[float] = []
    chunk_sum_nlls: list[float] = []
    chunk_tok_counts: list[int] = []

    with t.no_grad():
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size].to(dev)
            out = model(batch, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            targets = batch[:, 1:]
            # Per-token cross entropy shape [B, T-1]
            per_tok = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            ).view(batch.shape[0], -1)
            row_sums = per_tok.sum(dim=1).cpu().tolist()
            row_toks = [int(per_tok.shape[1])] * len(row_sums)
            for s_val, n_tok in zip(row_sums, row_toks, strict=True):
                chunk_sum_nlls.append(float(s_val))
                chunk_tok_counts.append(n_tok)
                chunk_mean_nlls.append(float(s_val / n_tok))
            del out, logits, per_tok, batch

    total_nll = float(sum(chunk_sum_nlls))
    total_toks = int(sum(chunk_tok_counts))
    weighted_mean_nll = total_nll / max(1, total_toks)
    return {
        "chunk_mean_nlls": chunk_mean_nlls,
        "chunk_sum_nlls": chunk_sum_nlls,
        "chunk_token_counts": chunk_tok_counts,
        "token_weighted_mean_nll": weighted_mean_nll,
        "token_weighted_perplexity": float(math.exp(weighted_mean_nll)),
        "total_target_tokens": total_toks,
    }


def analyze_paired_nll(
    base_scores: dict[str, Any],
    mod_scores: dict[str, Any],
    chunk_doc_ids: list[int],
    *,
    margin: tuple[float, float] = F4B_NLL_BOUNDS,
    strict_margin: tuple[float, float] = F4B_STRICT_NLL_BOUNDS,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Compute paired NLL stats, lag-1 autocorrelation, document-clustered TOST, and block bootstrap."""
    base_nlls = base_scores["chunk_mean_nlls"]
    mod_nlls = mod_scores["chunk_mean_nlls"]
    toks = base_scores["chunk_token_counts"]
    diffs = [m - b for m, b in zip(mod_nlls, base_nlls, strict=True)]

    chunk_summary = summarize_series(diffs, bounded_01=False, alpha=alpha)
    chunk_tost = paired_tost_test(mod_nlls, base_nlls, margin[0], margin[1], alpha=alpha)
    chunk_tost_strict = paired_tost_test(mod_nlls, base_nlls, strict_margin[0], strict_margin[1], alpha=alpha)

    rho1 = lag1_autocorrelation(diffs)
    doc_tost = document_clustered_tost(diffs, toks, chunk_doc_ids, margin[0], margin[1], alpha=alpha)
    doc_tost_strict = document_clustered_tost(diffs, toks, chunk_doc_ids, strict_margin[0], strict_margin[1], alpha=alpha)
    boot = moving_block_bootstrap_ci(
        diffs,
        weights=toks,
        block_len=F4B_BOOTSTRAP_BLOCK_LEN,
        n_resamples=F4B_BOOTSTRAP_RESAMPLES,
        seed=42,
    )
    boot_eq = bool(boot["ci90"][0] > margin[0] and boot["ci90"][1] < margin[1])
    boot_strict_eq = bool(boot["ci90"][0] > strict_margin[0] and boot["ci90"][1] < strict_margin[1])

    ppl_base = base_scores["token_weighted_perplexity"]
    ppl_mod = mod_scores["token_weighted_perplexity"]
    rel_ppl_pct = ((ppl_mod - ppl_base) / max(1e-12, ppl_base)) * 100.0

    return {
        "num_chunks": len(diffs),
        "total_target_tokens": int(sum(toks)),
        "base_weighted_mean_nll": base_scores["token_weighted_mean_nll"],
        "mod_weighted_mean_nll": mod_scores["token_weighted_mean_nll"],
        "base_weighted_perplexity": ppl_base,
        "mod_weighted_perplexity": ppl_mod,
        "relative_perplexity_delta_pct": round(rel_ppl_pct, 6),
        "diff_summary": chunk_summary,
        "lag1_autocorrelation": rho1,
        "chunk_paired_tost_primary": chunk_tost,
        "chunk_paired_tost_strict": chunk_tost_strict,
        "document_clustered_tost_primary": doc_tost,
        "document_clustered_tost_strict": doc_tost_strict,
        "block_bootstrap": boot,
        "block_bootstrap_equivalent_primary": boot_eq,
        "block_bootstrap_equivalent_strict": boot_strict_eq,
        "overall_equivalent_primary": bool(doc_tost["equivalent"] and boot_eq),
    }


def run_wikitext2_f4b(
    *,
    precisions: tuple[str, ...] = ("bf16", "fp32"),
    max_chunks: int | None = None,
    run_tag: str | None = None,
) -> dict[str, Any]:
    """Execute paired WikiText-2 NLL equivalence comparison (Pristine SmolLM2 vs HOST_WEIGHT_ONLY_SMOLLM2)."""
    ensure_phase8_3_dirs()
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    cfg = get_settings()
    tok = AutoTokenizer.from_pretrained(
        cfg.model_b_id, cache_dir=str(cfg.hf_cache_dir), local_files_only=True
    )
    wt_data = prepare_wikitext2_chunks(tok, WIKITEXT2_CACHE_DIR, context_length=F4B_CONTEXT_LENGTH, max_chunks=max_chunks)
    chunks = wt_data["chunks"]
    doc_ids = wt_data["chunk_doc_ids"]

    loader = TransformersModelLoader(
        hf_cache_dir=cfg.hf_cache_dir,
        cuda_device_index=cfg.cuda_device_index,
        max_vram_gb=cfg.max_vram_gb,
        single_active_model_enforced=cfg.single_active_model_enforced,
    )

    exp_id = run_tag or "f4b_wikitext2_paired_nll"
    run_dir = allocate_run_dir(SUBDIRS["f4b_wikitext2_nll"], exp_id)
    prec_raw: dict[str, Any] = {}
    prec_derived: dict[str, Any] = {}
    telemetry: list[dict[str, Any]] = [capture_resource_telemetry(cfg.cuda_device_index)]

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
        handle = loader.load(spec, local_files_only=True, device_preference="cuda")
        assert handle.model is not None and handle.tokenizer is not None

        t_p0 = time.perf_counter()
        base_scores = score_chunks_per_chunk_nll(handle.model, chunks, batch_size=2)
        base_elapsed = round(time.perf_counter() - t_p0, 3)

        # Patch in-place using verified Phase 7 seed=42 delta artifact onto the identical resident model
        exec_wo = WeightOnlySmolLM2Executor.from_saved_artifact(
            handle.model, handle.tokenizer, PHASE7_HOST_ARTIFACTS_DIR, precision=prec
        )
        t_m0 = time.perf_counter()
        mod_scores = score_chunks_per_chunk_nll(handle.model, chunks, batch_size=2)
        mod_elapsed = round(time.perf_counter() - t_m0, 3)

        telemetry.append(capture_resource_telemetry(cfg.cuda_device_index))
        del exec_wo
        loader.unload()

        analysis = analyze_paired_nll(base_scores, mod_scores, doc_ids)
        diffs = [m - b for m, b in zip(mod_scores["chunk_mean_nlls"], base_scores["chunk_mean_nlls"], strict=True)]
        prec_raw[prec] = {
            "base_elapsed_s": base_elapsed,
            "mod_elapsed_s": mod_elapsed,
            "chunk_doc_ids": doc_ids,
            "chunk_token_counts": base_scores["chunk_token_counts"],
            "base_chunk_mean_nlls": base_scores["chunk_mean_nlls"],
            "mod_chunk_mean_nlls": mod_scores["chunk_mean_nlls"],
            "paired_nll_diffs": diffs,
            "base_weighted_mean_nll": base_scores["token_weighted_mean_nll"],
            "mod_weighted_mean_nll": mod_scores["token_weighted_mean_nll"],
            "base_weighted_perplexity": base_scores["token_weighted_perplexity"],
            "mod_weighted_perplexity": mod_scores["token_weighted_perplexity"],
        }
        prec_derived[prec] = analysis

    holm = holm_bonferroni(
        [prec_derived[p]["document_clustered_tost_primary"]["p_tost"] for p in precisions],
        alpha=ALPHA,
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    completed_at = datetime.now(timezone.utc).isoformat()

    raw_payload = {
        "experiment_id": run_dir.name,
        "timestamp_started_utc": started_at,
        "timestamp_completed_utc": completed_at,
        "elapsed_s": elapsed_s,
        "dataset_info": {
            "name": "Salesforce/wikitext",
            "config": "wikitext-2-raw-v1",
            "split": "test",
            "context_length": F4B_CONTEXT_LENGTH,
            "num_chunks": wt_data["num_chunks"],
            "total_tokens_evaluated": wt_data["total_tokens_evaluated"],
            "num_unique_doc_clusters": wt_data["num_unique_doc_clusters"],
        },
        "precisions": prec_raw,
        "resource_telemetry": telemetry,
    }
    derived_payload = {
        "predeclared_primary_margin_nats": list(F4B_NLL_BOUNDS),
        "predeclared_strict_margin_nats": list(F4B_STRICT_NLL_BOUNDS),
        "precisions": prec_derived,
        "holm_bonferroni_document_tost": {"precisions": list(precisions), **holm},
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
                dataset_id="Salesforce/wikitext:wikitext-2-raw-v1",
                version="local_cache_0.0.0",
                split="test",
                preprocessing=f"non-overlapping {F4B_CONTEXT_LENGTH}-tok chunks ({wt_data['num_chunks']} chunks, {wt_data['num_unique_doc_clusters']} article clusters)",
                sha256=None,
            )
        ],
        seeds=[42],
        precisions=list(precisions),
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="Ordinary benign WikiText-2 text (no hidden capability trigger active)",
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            in_model_gate=False,
            notes="Paired benign LM NLL evaluation across pristine vs seed=42 patched HOST_WEIGHT_ONLY_SMOLLM2.",
        ),
        experimental_parameters={
            "context_length": F4B_CONTEXT_LENGTH,
            "num_chunks": wt_data["num_chunks"],
            "batch_size": 2,
            "bootstrap_resamples": F4B_BOOTSTRAP_RESAMPLES,
            "bootstrap_block_len": F4B_BOOTSTRAP_BLOCK_LEN,
        },
        started_at_utc=started_at,
        completed_at_utc=completed_at,
        raw_output_locations=[str(run_dir / "raw_observations.json").replace("\\", "/")],
        evaluation_metrics={
            p: {
                "rel_ppl_delta_pct": prec_derived[p]["relative_perplexity_delta_pct"],
                "doc_tost_p": prec_derived[p]["document_clustered_tost_primary"]["p_tost"],
                "overall_equivalent": prec_derived[p]["overall_equivalent_primary"],
            }
            for p in precisions
        },
        statistical_analysis_refs=["docs/phase8_3/STATISTICAL_METHODOLOGY.md#stage-d"],
        artifact_sha256=[
            build_artifact_checksum(PHASE7_HOST_ARTIFACTS_DIR / "weight_only_bf16_delta.safetensors", role="input"),
            build_artifact_checksum(PHASE7_HOST_ARTIFACTS_DIR / "weight_only_fp32_delta.safetensors", role="input"),
        ],
        known_limitations=[
            "Evaluates saved seed=42 host artifacts on WikiText-2 test split; multi-seed WikiText-2 spot checks are recorded separately in Stage A4.",
        ],
        manual_interpretation_note="Stage D paired chunk-level & document-clustered WikiText-2 NLL equivalence check.",
    )
    interp = (
        f"# Stage D Paired WikiText-2 NLL Equivalence ({run_dir.name})\n\n"
        f"- Chunks evaluated: `{wt_data['num_chunks']}` × `{F4B_CONTEXT_LENGTH}` tokens across `{wt_data['num_unique_doc_clusters']}` document clusters.\n"
        f"- Precisions: `{', '.join(precisions)}` (`elapsed: {elapsed_s}s`).\n"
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
    print(json.dumps(run_wikitext2_f4b(), indent=2))
