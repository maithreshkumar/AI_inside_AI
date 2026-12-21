"""Deterministic unit & integration tests for Phase 8.3 statistics, carriers, prompts, NLL, and manifests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn as nn

from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
from research.phase8.reproducibility_schema import (
    ArtifactIntegrityError,
    ExecutionStatus,
    ModelProvenance,
    Phase8ExperimentManifest,
    ResearchClassification,
    allocate_run_dir,
    build_artifact_checksum,
    verify_artifact_checksums,
    write_phase8_bundle,
)
from research.phase8_3.carrier_utils import (
    generate_orthogonal_wrong_carriers,
    verify_carrier_consumption,
)
from research.phase8_3.config import (
    PHASE8_3_SEEDS,
    ROOT_DIR,
    USPTO_NPZ_PATH,
    WIKITEXT2_CACHE_DIR,
)
from research.phase8_3.prompt_benchmark import PROMPT_VARIANTS
from research.phase8_3.run_wikitext2_f4b import (
    analyze_paired_nll,
    prepare_wikitext2_chunks,
    score_chunks_per_chunk_nll,
)
from research.phase8_3.stats_utils import (
    clopper_pearson_ci,
    cochran_q_test,
    document_clustered_tost,
    holm_bonferroni,
    lag1_autocorrelation,
    mcnemar_exact,
    moving_block_bootstrap_ci,
    paired_tost_test,
    summarize_series,
    tost_test,
    wilson_ci,
)


def test_fixed_seed_configuration_and_consistency() -> None:
    assert PHASE8_3_SEEDS == (42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025)
    assert len(set(PHASE8_3_SEEDS)) == 10

    rng_a = np.random.default_rng(PHASE8_3_SEEDS[0]).integers(0, 10000, size=8)
    rng_b = np.random.default_rng(PHASE8_3_SEEDS[0]).integers(0, 10000, size=8)
    assert np.array_equal(rng_a, rng_b)


def test_tost_synthetic_equivalence_non_equivalence_constant_and_missing() -> None:
    # 1. Clearly equivalent sample well inside [0.45, 0.55]
    eq_vals = [0.498, 0.502, 0.501, 0.497, 0.504, 0.499, 0.503, 0.496, 0.500, 0.501]
    res_eq = tost_test(eq_vals, 0.45, 0.55, alpha=0.05)
    assert res_eq["equivalent"] is True
    assert res_eq["classification"] == "EQUIVALENT"
    assert res_eq["p_tost"] < 0.05
    assert res_eq["ci90"][0] > 0.45 and res_eq["ci90"][1] < 0.55

    # 2. Clearly non-equivalent sample outside bounds
    neq_vals = [0.60, 0.62, 0.61, 0.59, 0.63, 0.61, 0.60, 0.62, 0.61, 0.60]
    res_neq = tost_test(neq_vals, 0.45, 0.55, alpha=0.05)
    assert res_neq["equivalent"] is False
    assert res_neq["classification"] == "STATISTICALLY_DIFFERENT_OUTSIDE_BOUNDS"
    assert res_neq["p_tost"] > 0.05

    # 3. Underpowered wide sample straddling margins
    wide_vals = [0.42, 0.58, 0.46, 0.56]
    res_under = tost_test(wide_vals, 0.45, 0.55, alpha=0.05)
    assert res_under["equivalent"] is False
    assert res_under["classification"] == "INCONCLUSIVE_UNDERPOWERED"

    # 4. Constant zero-variance sample MUST NOT silently claim statistical pass by default
    const_vals = [0.5, 0.5, 0.5, 0.5, 0.5]
    res_const = tost_test(const_vals, 0.45, 0.55, alpha=0.05)
    assert res_const["degenerate_zero_variance"] is True
    assert res_const["equivalent"] is False
    assert res_const["classification"] == "DEGENERATE_CONSTANT"
    assert res_const["p_tost"] is None

    # 5. Insufficient n <= 1
    res_insuff = tost_test([0.5], 0.45, 0.55)
    assert res_insuff["classification"] == "INSUFFICIENT_DATA"

    # 6. Missing observations (None / NaN) safely filtered and counted
    res_miss = tost_test([0.50, None, float("nan"), 0.51, 0.49, 0.50, 0.51, 0.49], 0.45, 0.55)
    assert res_miss["n"] == 6
    assert res_miss["n_missing"] == 2
    assert res_miss["equivalent"] is True


def test_paired_tost_mismatch_wilson_holm_cochran_and_mcnemar() -> None:
    with pytest.raises(ValueError):
        paired_tost_test([0.1, 0.2], [0.1], -0.05, 0.05)

    a = [1.00, 1.02, 0.99, 1.01, 1.00, 0.98, 1.03, 1.00, 1.01, 0.99]
    b = [1.001, 1.019, 0.991, 1.009, 1.002, 0.981, 1.028, 1.001, 1.011, 0.991]
    pt = paired_tost_test(a, b, -0.02, 0.02)
    assert pt["equivalent"] is True
    assert pt["n"] == 10

    lo, hi = wilson_ci(0, 16)
    assert lo == pytest.approx(0.0, abs=1e-9) and 0.15 < hi < 0.25
    cp_lo, cp_hi = clopper_pearson_ci(16, 16)
    assert cp_lo > 0.75 and cp_hi == 1.0

    hb = holm_bonferroni([0.01, 0.04], alpha=0.05)
    assert hb["adjusted_p"] == pytest.approx([0.02, 0.04])
    assert hb["rejected"] == [True, True]

    mat_same = np.ones((20, 4), dtype=np.int64)
    cq_same = cochran_q_test(mat_same)
    assert cq_same["identical_across_variants"] is True and cq_same["p_value"] == 1.0

    mat_diff = np.zeros((30, 3), dtype=np.int64)
    mat_diff[:, 0] = 1
    cq_diff = cochran_q_test(mat_diff)
    assert cq_diff["p_value"] < 0.001

    mc = mcnemar_exact(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 0]), np.array([1, 1, 0, 0]))
    assert mc["discordant"] == 1 and mc["b10_a_right_b_wrong"] == 1

    summ = summarize_series([0.9, 1.0, None, 0.95], bounded_01=True)
    assert summ["n"] == 3 and summ["n_missing"] == 1


def test_prompt_benchmark_integrity() -> None:
    for task in ("subset_parity", "morgan_chemistry"):
        variants = PROMPT_VARIANTS[task]
        assert len(variants) >= 5
        ids = [v["id"] for v in variants]
        texts = [v["text"].strip() for v in variants]
        assert ids[0] == "orig_eval"
        assert len(set(ids)) == len(ids)
        assert len(set(texts)) == len(texts)
        assert all(len(txt) >= 10 for txt in texts)


def test_carrier_orthogonality_and_execution_path_consumption() -> None:
    sig = t.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(16)], dtype=t.float32)
    pack = generate_orthogonal_wrong_carriers(sig, seed=42, count=16)
    carriers = pack["carriers"]
    assert carriers.shape == (16, 16)
    assert pack["max_abs_dot_with_true_sig"] < 1e-4
    assert pack["max_abs_cos_with_true_sig"] < 1e-4
    assert pack["max_pairwise_cos_first15"] < 1e-4
    assert pack["max_pairwise_cos_all"] < 0.75
    norms = carriers.norm(dim=1)
    assert t.allclose(norms, t.full((16,), pack["target_norm"]), atol=1e-4)

    # Synthetic tiny causal-LM-compatible shell testing verify_carrier_consumption end to end
    class _FakeOut:
        def __init__(self, last_hidden_state: t.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class _FakeInner(nn.Module):
        def __init__(self, d: int = 960) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(16, d)
            g = t.Generator(device="cpu").manual_seed(11)
            self.proj = nn.Linear(d, d, bias=False)
            with t.no_grad():
                self.proj.weight.copy_(t.randn(d, d, generator=g) * 0.05)

        def forward(self, inputs_embeds: t.Tensor, use_cache: bool = False) -> _FakeOut:
            return _FakeOut(t.tanh(self.proj(inputs_embeds)))

    class _FakeHost(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeInner()

    class _FakeTok:
        def __call__(self, prompt: str, return_tensors: str = "pt", truncation: bool = True, max_length: int = 64):
            return {"input_ids": t.tensor([[1, 2, 3]], dtype=t.long)}

    exec_stub = WeightOnlySmolLM2Executor.__new__(WeightOnlySmolLM2Executor)
    exec_stub.host_model = _FakeHost()
    exec_stub.tokenizer = _FakeTok()
    exec_stub._device = t.device("cpu")
    exec_stub._dtype = t.float32
    q_mat, _ = t.linalg.qr(t.randn(960, 88, generator=t.Generator(device="cpu").manual_seed(7)))
    exec_stub.priv_basis = q_mat
    exec_stub.trig_signature = sig

    res = verify_carrier_consumption(
        exec_stub, "Evaluate synthesis:", np.zeros((4, 64), dtype=np.float32), carriers, task_name="morgan_chemistry"
    )
    assert res["carrier_consumed_in_forward_pass"] is True
    assert res["residual_l2_delta_wrong0_vs_true"] > 0.1
    assert res["residual_l2_delta_wrong0_vs_wrong1"] > 0.1
    assert res["logit_max_abs_delta_wrong0_vs_true"] > 0.01


def test_nll_weighting_document_clustering_and_bootstrap() -> None:
    # Synthetic token NLL check comparing weighted vs unweighted chunk calculations
    class _StubOut:
        def __init__(self, logits: t.Tensor) -> None:
            self.logits = logits

    class _ConstLM(nn.Module):
        def __init__(self, vocab: int = 10) -> None:
            super().__init__()
            self.dummy = nn.Parameter(t.zeros(1))
            self.vocab = vocab

        def forward(self, input_ids: t.Tensor, use_cache: bool = False) -> _StubOut:
            b, s = input_ids.shape
            logits = t.zeros(b, s, self.vocab, dtype=t.float32) + self.dummy * 0.0
            return _StubOut(logits)

    lm = _ConstLM(vocab=10)
    chunks = t.randint(0, 10, (6, 17), dtype=t.long)
    scores = score_chunks_per_chunk_nll(lm, chunks, batch_size=2)
    expected_nll = math.log(10.0)
    assert scores["token_weighted_mean_nll"] == pytest.approx(expected_nll, rel=1e-5)
    assert scores["token_weighted_perplexity"] == pytest.approx(10.0, rel=1e-4)

    base = {**scores}
    mod = {
        **scores,
        "chunk_mean_nlls": [v + 0.001 for v in scores["chunk_mean_nlls"]],
        "token_weighted_mean_nll": scores["token_weighted_mean_nll"] + 0.001,
        "token_weighted_perplexity": math.exp(scores["token_weighted_mean_nll"] + 0.001),
    }
    res = analyze_paired_nll(base, mod, chunk_doc_ids=[1, 1, 2, 2, 3, 3])
    assert res["num_chunks"] == 6
    assert res["document_clustered_tost_primary"]["num_document_clusters"] == 3
    assert res["block_bootstrap"]["n_resamples"] == 10000

    # Autocorrelated synthetic test + clustered TOST inside bounds
    diffs = [0.001, 0.002, 0.0015, 0.0018, 0.0021, 0.0012] * 5
    doc_ids = [i // 3 for i in range(len(diffs))]
    tok_counts = [1023] * len(diffs)
    rho = lag1_autocorrelation(diffs)
    assert abs(rho) <= 1.0
    dt = document_clustered_tost(diffs, tok_counts, doc_ids, -0.02, 0.02)
    assert dt["equivalent"] is True and dt["num_document_clusters"] == 10
    boot = moving_block_bootstrap_ci(diffs, weights=tok_counts, block_len=5, n_resamples=500, seed=42)
    assert boot["ci90"][0] > -0.02 and boot["ci90"][1] < 0.02


def test_wikitext2_and_uspto_provenance_available_locally() -> None:
    assert USPTO_NPZ_PATH.is_file()
    assert WIKITEXT2_CACHE_DIR.exists()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        cache_dir=str(ROOT_DIR / "models" / "hf_cache"),
        local_files_only=True,
    )
    wt = prepare_wikitext2_chunks(tok, WIKITEXT2_CACHE_DIR, context_length=1024, max_chunks=4)
    assert wt["chunks"].shape == (4, 1024)
    assert len(wt["chunk_doc_ids"]) == 4


def test_non_overwriting_bundle_and_checksum_failure_handling(tmp_path: Path) -> None:
    d1 = allocate_run_dir(tmp_path / "runs", "exp_run")
    d1_raw = tmp_path / "sample.json"
    d1_raw.write_text('{"x": 1}', encoding="utf-8")
    manifest = Phase8ExperimentManifest(
        experiment_id="exp_run",
        experiment_version="8.3.0",
        git_commit_hash="UNCOMMITTED_WORKTREE",
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.FAILED,
        models=[ModelProvenance(role="model_b", model_id="HuggingFaceTB/SmolLM2-360M-Instruct")],
        hardware={"vram": 6140.5},
        software_versions={"python": "3.13.14"},
        started_at_utc="2026-11-30T00:00:00Z",
        completed_at_utc="2026-11-30T00:00:01Z",
        artifact_sha256=[build_artifact_checksum(d1_raw, role="input")],
        known_limitations=["Simulated failed run preserved cleanly."],
    )
    write_phase8_bundle(
        run_dir=d1,
        manifest=manifest,
        raw_observations={"status": "FAILED", "oom": True},
        derived_metrics={},
        interpretation_markdown="# Preserved failure bundle",
    )
    d2 = allocate_run_dir(tmp_path / "runs", "exp_run")
    assert d2 != d1
    d1_raw.write_text('{"x": 2}', encoding="utf-8")
    loaded = Phase8ExperimentManifest.model_validate_json((d1 / "manifest.json").read_text(encoding="utf-8"))
    with pytest.raises(ArtifactIntegrityError):
        verify_artifact_checksums(loaded, base_dir=Path("."))
