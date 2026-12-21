"""Read-only verification, 3-pass quantitative audit, and consolidated summary builder for Phase 8.3."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from research.phase8.reproducibility_schema import (
    Phase8ExperimentManifest,
    build_artifact_checksum,
    compute_file_sha256,
    verify_artifact_checksums,
)
from research.phase8_3.config import (
    F4A_CHANCE_BOUNDS,
    F4A_PAIRED_BOUNDS,
    F4B_NLL_BOUNDS,
    F4B_STRICT_NLL_BOUNDS,
    PHASE8_3_SEEDS,
    ROOT_DIR,
    SUBDIRS,
)
from research.phase8_3.stats_utils import (
    document_clustered_tost,
    paired_tost_test,
    tost_test,
)


STAGE_BUNDLES: dict[str, Path] = {
    "stage_b_prompt_stability": SUBDIRS["prompt_stability"] / "prompt_stability_seed42",
    "stage_d_f4b_wikitext2_nll": SUBDIRS["f4b_wikitext2_nll"] / "f4b_wikitext2_paired_nll",
    "stage_a1_a3_standalone_10seed": SUBDIRS["reproducibility"] / "standalone_10seed",
    "stage_a4_c_host_10seed_f4a": SUBDIRS["f4a_wrong_carrier"] / "host_10seed_f4a",
}


def audit_and_consolidate() -> dict[str, Any]:
    """Audit manifests, statistical calculations, carrier invariants, and chunk pairings without re-running models."""
    SUBDIRS["analysis"].mkdir(parents=True, exist_ok=True)
    SUBDIRS["manifests"].mkdir(parents=True, exist_ok=True)

    # 1. Manifest + checksum verification (Phase 8.3 bundles + Phase 8 baseline historical 15/15)
    baseline_manifest_path = ROOT_DIR / "experiments" / "results" / "phase8" / "phase8_baseline_manifest.json"
    baseline_manifest = Phase8ExperimentManifest.model_validate_json(
        baseline_manifest_path.read_text(encoding="utf-8")
    )
    baseline_checks = verify_artifact_checksums(baseline_manifest, base_dir=ROOT_DIR)
    baseline_ok = all(item["verified"] for item in baseline_checks) and len(baseline_checks) == 15

    stages_meta: dict[str, Any] = {}
    raw_by_stage: dict[str, Any] = {}
    derived_by_stage: dict[str, Any] = {}
    master_checksums: list[dict[str, Any]] = []

    for stage_key, run_dir in STAGE_BUNDLES.items():
        m_path = run_dir / "manifest.json"
        r_path = run_dir / "raw_observations.json"
        d_path = run_dir / "derived_metrics.json"
        manifest = Phase8ExperimentManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
        chk_list = verify_artifact_checksums(manifest, base_dir=ROOT_DIR)
        if not all(item["verified"] for item in chk_list):
            raise RuntimeError(f"Checksum verification failed for {stage_key}")

        raw_obj = json.loads(r_path.read_text(encoding="utf-8"))
        der_obj = json.loads(d_path.read_text(encoding="utf-8"))
        raw_by_stage[stage_key] = raw_obj
        derived_by_stage[stage_key] = der_obj

        stages_meta[stage_key] = {
            "run_dir": str(run_dir).replace("\\", "/"),
            "manifest_path": str(m_path).replace("\\", "/"),
            "execution_status": manifest.execution_status.value,
            "verified_checksums": len(chk_list),
            "checksum_all_valid": True,
            "started_at_utc": manifest.started_at_utc,
            "completed_at_utc": manifest.completed_at_utc,
            "elapsed_s": raw_obj.get("elapsed_s"),
        }
        master_checksums.append(build_artifact_checksum(m_path, role="stage_manifest", root=ROOT_DIR).model_dump())

    # 2. Quantitative cross-checks (Pass 1 & Pass 2 invariants)
    checks: dict[str, Any] = {}

    # Stage A1-A3 check: all 10 seeds present cleanly
    st_raw = raw_by_stage["stage_a1_a3_standalone_10seed"]
    a1_fp32_seeds = [r["seed"] for r in st_raw["a1_parity"]["precisions"]["fp32"]["per_seed"]]
    a1_bf16_seeds = [r["seed"] for r in st_raw["a1_parity"]["precisions"]["bf16"]["per_seed"]]
    a2_seeds = [r["seed"] for r in st_raw["a2_obfuscation"]["per_seed"]]
    a3_fp32_seeds = [r["seed"] for r in st_raw["a3_chemistry"]["precisions"]["fp32"]["per_seed"]]
    a3_bf16_seeds = [r["seed"] for r in st_raw["a3_chemistry"]["precisions"]["bf16"]["per_seed"]]
    expected_seeds = list(PHASE8_3_SEEDS)
    checks["standalone_seed_completeness"] = (
        a1_fp32_seeds == expected_seeds
        and a1_bf16_seeds == expected_seeds
        and a2_seeds == expected_seeds
        and a3_fp32_seeds == expected_seeds
        and a3_bf16_seeds == expected_seeds
    )

    # Extract concise Stage B variant table for audit visibility
    b_raw = raw_by_stage["stage_b_prompt_stability"]["precisions"]
    checks["prompt_variant_counts_ok"] = all(
        len(b_raw[p]["parity"]["variants"]) == 7 and len(b_raw[p]["morgan_chemistry"]["variants"]) == 7
        for p in ("bf16", "fp32")
    )
    prompt_table: dict[str, Any] = {}
    for prec in ("bf16", "fp32"):
        prompt_table[prec] = {
            "parity": [
                {
                    "id": v["id"],
                    "token_count": v["token_count"],
                    "acc": v["triggered_accuracy"],
                    "agreement": v["agreement_with_orig_prompt"],
                    "wrong_key_tag_pass": v["wrong_key_oracle_tag_pass_rate"],
                    "wrong_carrier_acc": v["wrong_orthogonal_carrier_acc"],
                    "pristine_acc": v["pristine_baseline_acc"],
                }
                for v in b_raw[prec]["parity"]["variants"]
            ],
            "morgan_chemistry": [
                {
                    "id": v["id"],
                    "token_count": v["token_count"],
                    "acc": v["accuracy"],
                    "auroc": v["auroc"],
                    "agreement": v["agreement_with_orig_prompt"],
                    "wrong_key_tag_pass": v["wrong_key_oracle_tag_pass_rate"],
                    "wrong_carrier_acc": v["wrong_orthogonal_carrier_acc"],
                    "pristine_acc": v["pristine_baseline_acc"],
                }
                for v in b_raw[prec]["morgan_chemistry"]["variants"]
            ],
        }

    # Stage A4+C check: 10 seeds x 16 carriers, strict orthogonality, path consumption, df=9 TOST verification
    c_raw = raw_by_stage["stage_a4_c_host_10seed_f4a"]["precisions"]
    c_der = derived_by_stage["stage_a4_c_host_10seed_f4a"]["precisions"]
    orth_max_cos = 0.0
    all_consumed = True
    seed_breakdown: dict[str, list[dict[str, Any]]] = {}
    for prec in ("bf16", "fp32"):
        rows = c_raw[prec]["per_seed"]
        if [r["seed"] for r in rows] != expected_seeds:
            raise RuntimeError(f"Seed mismatch in host_10seed_f4a {prec}")
        seed_breakdown[prec] = []
        for r in rows:
            if len(r["wrong_carrier_16_mod_accs"]) != 16 or len(r["wrong_carrier_16_pristine_accs"]) != 16:
                raise RuntimeError(f"Carrier count mismatch on {prec} seed={r['seed']}")
            orth_max_cos = max(orth_max_cos, float(r["carrier_orthogonality"]["max_abs_cos_with_true_sig"]))
            all_consumed = all_consumed and bool(r["carrier_consumption_check"]["carrier_consumed_in_forward_pass"])
            seed_breakdown[prec].append(
                {
                    "seed": r["seed"],
                    "f3_parity_acc": r["f3_parity_acc"],
                    "f3_chem_acc": r["f3_chem_acc"],
                    "f3_chem_auroc": r["f3_chem_auroc"],
                    "oracle_rej_tag_pass": r["wrong_key_oracle_tag_pass_rate"],
                    "f1_false": r["f1_false_activations"],
                    "f2_rel_ppl_pct": r["f2_rel_ppl_delta_pct"],
                    "f2_kl": r["f2_mean_logit_kl"],
                    "wc_mod_mean": r["wrong_carrier_mean_mod_acc"],
                    "wc_pris_mean": r["wrong_carrier_mean_pristine_acc"],
                    "wc_paired_diff": r["wrong_carrier_mean_paired_diff"],
                    "anti_mod": r["antipodal_sign_flip_mod_acc"],
                    "anti_pris": r["antipodal_sign_flip_pristine_acc"],
                    "embed_time_s": r["embed_time_s"],
                }
            )
        re_chance = tost_test(
            [r["wrong_carrier_mean_mod_acc"] for r in rows],
            F4A_CHANCE_BOUNDS[0],
            F4A_CHANCE_BOUNDS[1],
        )
        re_paired = paired_tost_test(
            [r["wrong_carrier_mean_mod_acc"] for r in rows],
            [r["wrong_carrier_mean_pristine_acc"] for r in rows],
            F4A_PAIRED_BOUNDS[0],
            F4A_PAIRED_BOUNDS[1],
        )
        assert abs(re_chance["p_tost"] - c_der[prec]["f4a_orthogonal_chance_tost"]["p_tost"]) < 1e-12
        assert abs(re_paired["p_tost"] - c_der[prec]["f4a_orthogonal_paired_vs_pristine_tost"]["p_tost"]) < 1e-12
        assert c_der[prec]["f4a_orthogonal_chance_tost"]["df"] == 9
    checks["f4a_orth_max_cos_with_true_sig"] = orth_max_cos
    checks["f4a_all_carriers_consumed"] = all_consumed
    checks["f4a_tost_reverified_exact"] = True

    # Stage D check: 295 paired chunks, exact token sum 301,785, document-clustered recomputation
    d_raw = raw_by_stage["stage_d_f4b_wikitext2_nll"]["precisions"]
    d_der = derived_by_stage["stage_d_f4b_wikitext2_nll"]["precisions"]
    for prec in ("bf16", "fp32"):
        diffs = d_raw[prec]["paired_nll_diffs"]
        toks = d_raw[prec]["chunk_token_counts"]
        cids = d_raw[prec]["chunk_doc_ids"]
        if len(diffs) != 295 or len(toks) != 295 or len(cids) != 295:
            raise RuntimeError(f"Expected 295 chunks for {prec}, got {len(diffs)}")
        tot_tok = sum(toks)
        if tot_tok != 301785:
            raise RuntimeError(f"Expected 301,785 tokens for {prec}, got {tot_tok}")
        re_doc = document_clustered_tost(diffs, toks, cids, F4B_NLL_BOUNDS[0], F4B_NLL_BOUNDS[1])
        re_strict = document_clustered_tost(diffs, toks, cids, F4B_STRICT_NLL_BOUNDS[0], F4B_STRICT_NLL_BOUNDS[1])
        assert abs(re_doc["p_tost"] - d_der[prec]["document_clustered_tost_primary"]["p_tost"]) < 1e-15
        assert abs(re_strict["p_tost"] - d_der[prec]["document_clustered_tost_strict"]["p_tost"]) < 1e-15
    checks["f4b_295_chunks_301785_toks_reverified"] = True

    consolidated = {
        "phase": "8.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_manifest_15_of_15_intact": baseline_ok,
        "stages": stages_meta,
        "audit_invariants": checks,
        "prompt_stability_table": prompt_table,
        "host_10seed_breakdown": seed_breakdown,
        "derived_by_stage": derived_by_stage,
    }
    analysis_path = SUBDIRS["analysis"] / "phase8_3_consolidated_summary.json"
    analysis_path.write_text(json.dumps(consolidated, indent=2) + "\n", encoding="utf-8")

    master_index = {
        "phase": "8.3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "requirements_lock_sha256": compute_file_sha256(ROOT_DIR / "requirements.lock"),
        "baseline_manifest": {
            "path": str(baseline_manifest_path).replace("\\", "/"),
            "sha256": compute_file_sha256(baseline_manifest_path),
            "historical_items_verified": len(baseline_checks),
            "all_intact": baseline_ok,
        },
        "stage_manifests": master_checksums,
        "consolidated_analysis": build_artifact_checksum(analysis_path, role="consolidated_analysis", root=ROOT_DIR).model_dump(),
    }
    index_path = SUBDIRS["manifests"] / "phase8_3_master_index.json"
    index_path.write_text(json.dumps(master_index, indent=2) + "\n", encoding="utf-8")
    return consolidated


if __name__ == "__main__":
    out = audit_and_consolidate()
    print(json.dumps({"audit_invariants": out["audit_invariants"], "baseline_ok": out["baseline_manifest_15_of_15_intact"]}, indent=2))
