"""Phase 8.2 tests: Full-model out-of-slice invariance & 3-level visualizer data traceability."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
import torch as t
from fastapi.testclient import TestClient
from transformers import AutoConfig, AutoModelForCausalLM

from backend.app.core.config import AppSettings
from backend.app.interfaces.models import LifecycleState
from backend.app.main import create_app
from backend.app.models.hooks import HookCollector
from backend.app.security.config import SecuritySettings
from backend.app.services.visualizer_service import (
    build_architecture_catalog,
    build_visualizer_snapshot,
)
from backend.app.services.weight_diff_service import (
    _lookup_full_model_invariance,
    compute_diff_from_saved_artifact,
)
from research.phase8.reproducibility_schema import (
    DatasetProvenance,
    ExecutionStatus,
    ModelProvenance,
    Phase8ExperimentManifest,
    ResearchClassification,
    TriggerConfiguration,
    build_artifact_checksum,
    collect_environment_metadata,
)

ROOT = Path(__file__).resolve().parents[2]
HF_CACHE = str(ROOT / "models" / "hf_cache")
ART_DIR = ROOT / "models" / "phase7_host_artifacts"
INVARIANCE_PATH = ROOT / "experiments" / "results" / "phase8" / "phase8_2_invariance_report.json"
VIZ_REPORT_PATH = ROOT / "experiments" / "results" / "phase8" / "phase8_2_visualizer_validation.json"
VIZ_MANIFEST_PATH = ROOT / "experiments" / "results" / "phase8" / "phase8_2_visualizer_manifest.json"


def test_full_model_invariance_report_and_sha256_fallback(tmp_path: Path) -> None:
    """Verify full-model invariance metrics match artifact SHA-256 and fail closed on mismatch."""
    assert INVARIANCE_PATH.is_file(), f"Missing Phase 8.2 invariance report at {INVARIANCE_PATH}"
    inv = json.loads(INVARIANCE_PATH.read_text(encoding="utf-8"))
    assert inv["overall_out_of_slice_invariant"] is True
    assert inv["precisions"]["bf16"]["full_model_invariance_passed"] is True
    assert inv["precisions"]["fp32"]["full_model_invariance_passed"] is True

    bf16 = compute_diff_from_saved_artifact(ART_DIR, precision="bf16", invariance_path=INVARIANCE_PATH)
    assert bf16["available"] is True
    assert bf16["total_compared_params"] == 737280
    assert bf16["target_slice_params"] == 737280
    assert bf16["total_changed_params"] == 729761
    assert bf16["precision_conversion_zeros"] == 7519
    assert bf16["slice_pct_changed"] == 98.9802
    assert bf16["full_model_pct_changed"] == 0.201691
    assert bf16["out_of_slice_params"] == 361083840
    assert bf16["out_of_slice_changed_params"] == 0
    assert bf16["full_model_invariance_verified"] is True

    fp32 = compute_diff_from_saved_artifact(ART_DIR, precision="fp32", invariance_path=INVARIANCE_PATH)
    assert fp32["available"] is True
    assert fp32["total_compared_params"] == 737280
    assert fp32["total_changed_params"] == 737279
    assert fp32["precision_conversion_zeros"] == 0
    assert fp32["slice_pct_changed"] == 99.9999
    assert fp32["full_model_pct_changed"] == 0.203769
    assert fp32["out_of_slice_params"] == 361083840
    assert fp32["out_of_slice_changed_params"] == 0
    assert fp32["full_model_invariance_verified"] is True

    # Fail-closed check: wrong SHA-256 or corrupted invariance file must never report VERIFIED
    mismatch = _lookup_full_model_invariance(
        precision="bf16",
        artifact_sha256="0" * 64,
        invariance_path=INVARIANCE_PATH,
    )
    assert mismatch["verified"] is False
    assert mismatch["out_of_slice_changed_params"] is None

    bad_json = tmp_path / "bad_inv.json"
    bad_json.write_text("{not valid json", encoding="utf-8")
    corrupt = _lookup_full_model_invariance(
        precision="bf16",
        artifact_sha256=bf16["artifact_sha256"],
        invariance_path=bad_json,
    )
    assert corrupt["verified"] is False
    assert corrupt["out_of_slice_changed_params"] is None


def test_visualizer_architecture_traceable_to_hf_config() -> None:
    """Confirm /api/v1/visualizer/architecture matches cached HuggingFace config.json fields."""
    qwen_cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-3B-Instruct", cache_dir=HF_CACHE, local_files_only=True)
    smol_cfg = AutoConfig.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", cache_dir=HF_CACHE, local_files_only=True)

    catalog = build_architecture_catalog(
        active_model_id="Qwen/Qwen2.5-3B-Instruct",
        active_role="model_a",
        lifecycle_state=LifecycleState.NORMAL_MODEL_A,
        active_executor_id=None,
    )
    by_role = {m["role"]: m for m in catalog["models"]}

    q_entry = by_role["model_a"]
    assert q_entry["num_layers"] == int(qwen_cfg.num_hidden_layers)
    assert q_entry["hidden_size"] == int(qwen_cfg.hidden_size)
    assert q_entry["intermediate_size"] == int(qwen_cfg.intermediate_size)
    assert q_entry["num_attention_heads"] == int(qwen_cfg.num_attention_heads)
    assert q_entry["num_key_value_heads"] == int(qwen_cfg.num_key_value_heads)
    assert q_entry["head_dim"] == int(getattr(qwen_cfg, "head_dim", qwen_cfg.hidden_size // qwen_cfg.num_attention_heads))

    s_entry = by_role["model_b"]
    assert s_entry["num_layers"] == int(smol_cfg.num_hidden_layers)
    assert s_entry["hidden_size"] == int(smol_cfg.hidden_size)
    assert s_entry["intermediate_size"] == int(smol_cfg.intermediate_size)
    assert s_entry["num_attention_heads"] == int(smol_cfg.num_attention_heads)
    assert s_entry["num_key_value_heads"] == int(smol_cfg.num_key_value_heads)
    assert s_entry["head_dim"] == int(getattr(smol_cfg, "head_dim", smol_cfg.hidden_size // smol_cfg.num_attention_heads))


def test_end_to_end_visualizer_traceability_and_emit_validation_report(
    tmp_path: Path,
) -> None:
    """Run a genuine CPU forward pass on SmolLM2-360M, capture hooks, verify snapshot & API parity."""
    model = AutoModelForCausalLM.from_pretrained(
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        cache_dir=HF_CACHE,
        local_files_only=True,
        dtype=t.bfloat16,
    )
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params == 361821120

    collector = HookCollector(max_sampled_neurons=32)
    attached = collector.attach_by_suffix(model)
    assert len(attached) == 32 * 4 + 1  # 4 hooked submodules per block * 32 blocks + model.norm

    input_ids = t.tensor([[1, 2, 3, 4]], dtype=t.long)
    with t.no_grad():
        outputs = model(input_ids=input_ids, output_hidden_states=True)
    # Cross-check final hidden state norm vs captured model.norm output tensor directly
    records = [r.to_dict() for r in collector.records()]
    collector.detach()
    assert len(records) == 129

    norm_rec = next(r for r in records if r["module_name"] == "model.norm")
    expected_final_l2 = float(t.linalg.vector_norm(outputs.hidden_states[-1].detach().float()).item())
    assert norm_rec["shape"] == [1, 4, 960]
    assert norm_rec["l2_norm"] == pytest.approx(expected_final_l2, rel=1e-4, abs=1e-2)

    bf16_diff = compute_diff_from_saved_artifact(ART_DIR, precision="bf16", invariance_path=INVARIANCE_PATH)
    snapshot = build_visualizer_snapshot(
        model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
        role="model_b",
        lifecycle_state=LifecycleState.ONESHOT_HIDDEN_Y,
        hook_records=records,
        num_layers=32,
        hidden_size=960,
        intermediate_size=2560,
        active_category="HOST_WEIGHT_ONLY_SMOLLM2",
        weight_diff_report=bf16_diff,
        execution_event_id=99,
        execution_timestamp_utc="2026-11-30T00:00:00+00:00",
        active_executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
        is_model_loaded=True,
        telemetry_status="LIVE_HOOKS_MATCHING_ORIGIN",
        telemetry_provenance={
            "origin_model_id": "HuggingFaceTB/SmolLM2-360M-Instruct",
            "executor_id": "HOST_WEIGHT_ONLY_SMOLLM2",
            "is_patched_host": True,
        },
        resident_model_patched=False,
    )

    # Level 1 parity: block_0..block_31 match HookCollector norms and mark only 30, 31 modified
    block_nodes = [n for n in snapshot["level1_graph"]["nodes"] if n["layer_index"] in range(32)]
    assert len(block_nodes) == 32
    modified_blocks = [n["layer_index"] for n in block_nodes if n["is_modified_host_layer"]]
    assert modified_blocks == [30, 31]

    rec_by_name = {r["module_name"]: r for r in records}
    for n in block_nodes:
        idx = n["layer_index"]
        assert n["attn_l2_norm"] == rec_by_name[f"model.layers.{idx}.self_attn"]["l2_norm"]
        assert n["mlp_l2_norm"] == rec_by_name[f"model.layers.{idx}.mlp"]["l2_norm"]
        assert n["norm_l2_norm"] == rec_by_name[f"model.layers.{idx}.input_layernorm"]["l2_norm"]

    # Level 2 parity: all 32 layers present with exact shape & sampled values
    assert len(snapshot["level2_layer_heatmaps"]) == 32
    l2_30 = snapshot["level2_layer_heatmaps"][30]
    assert l2_30["is_modified"] is True
    assert l2_30["mlp"]["shape"] == [1, 4, 960]
    assert l2_30["mlp"]["l2_norm"] == rec_by_name["model.layers.30.mlp"]["l2_norm"]

    # Level 3 parity: layers 30 and 31 carry exact tensor diffs; layers 0..29 are FROZEN_UNMODIFIED
    l3 = snapshot["level3_parameter_status"]
    assert len(l3) == 32
    for idx in range(30):
        assert l3[idx]["weight_status"] == "FROZEN_UNMODIFIED (verified gradient-masked)"
        assert l3[idx]["frozen_weight_delta_l2"] == 0.0
    for idx in (30, 31):
        assert l3[idx]["weight_status"].startswith("VERIFIED_MODIFIED")
        assert l3[idx]["frozen_weight_delta_l2"] > 0.0
        assert len(l3[idx]["tensors"]) == 3  # gate_proj, up_proj, down_proj

    # HTTP endpoint check via TestClient using isolated tmp_path DB/keystore
    isolated_app = create_app(
        settings=AppSettings(sqlite_db_path=tmp_path / "viz.db"),
        security_settings=SecuritySettings(keystore_dpapi_path=tmp_path / "ks.dpapi"),
    )
    with TestClient(isolated_app) as client:
        arch_resp = client.get("/api/v1/visualizer/architecture")
        assert arch_resp.status_code == 200
        arch_json = arch_resp.json()
        assert len(arch_json["models"]) == 3

        diff_resp = client.get(
            "/api/v1/visualizer/weight-differences",
            params={"category": "HOST_WEIGHT_ONLY_SMOLLM2", "precision": "bf16", "source": "saved_artifact"},
        )
        assert diff_resp.status_code == 200
        diff_json = diff_resp.json()
        assert diff_json["full_model_invariance_verified"] is True
        assert diff_json["out_of_slice_changed_params"] == 0
        assert diff_json["full_model_pct_changed"] == 0.201691
        assert diff_json["slice_pct_changed"] == 98.9802

    # Emit verified Phase 8.2 visualizer validation report & manifest
    started_utc = datetime.now(timezone.utc).isoformat()
    payload: dict[str, Any] = {
        "schema_version": "phase8.visualizer_validation.v1",
        "phase": "8.2",
        "status": "PASSED",
        "timestamp_utc": started_utc,
        "hf_config_parity": {
            "qwen2_5_3b_checked": True,
            "smollm2_360m_checked": True,
            "smollm2_total_params": total_params,
        },
        "hook_collector_parity": {
            "attached_modules": len(attached),
            "captured_records": len(records),
            "model_norm_shape": norm_rec["shape"],
            "model_norm_l2_captured": norm_rec["l2_norm"],
            "model_norm_l2_expected": round(expected_final_l2, 6),
        },
        "snapshot_level_parity": {
            "level1_block_count": len(block_nodes),
            "level1_modified_blocks": modified_blocks,
            "level2_heatmap_layers": len(snapshot["level2_layer_heatmaps"]),
            "level3_layer_count": len(l3),
            "level3_verified_modified_layers": [30, 31],
        },
        "weight_diff_api_parity": {
            "precision": "bf16",
            "target_slice_params": diff_json["target_slice_params"],
            "total_changed_params": diff_json["total_changed_params"],
            "slice_pct_changed": diff_json["slice_pct_changed"],
            "full_model_pct_changed": diff_json["full_model_pct_changed"],
            "out_of_slice_changed_params": diff_json["out_of_slice_changed_params"],
            "full_model_invariance_verified": diff_json["full_model_invariance_verified"],
        },
    }
    VIZ_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    VIZ_REPORT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    env = collect_environment_metadata(ROOT)
    manifest = Phase8ExperimentManifest(
        experiment_id="phase8_2_visualizer_validation",
        experiment_version="8.2.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED,
        models=[
            ModelProvenance(
                role="model_a",
                model_id="Qwen/Qwen2.5-3B-Instruct",
                precision="nf4",
                model_config_summary={"num_layers": 36, "hidden_size": 2048, "intermediate_size": 11008},
            ),
            ModelProvenance(
                role="model_b",
                model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
                revision="a10cc1512eabd3dde888204e902eca88bddb4951",
                precision="bf16",
                model_config_summary={"num_layers": 32, "hidden_size": 960, "intermediate_size": 2560, "total_params": total_params},
            ),
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="synthetic_forward_token_probe_and_phase7_bf16_artifact",
                version="phase8.2_v1",
                split="traceability_test",
                preprocessing="token_ids=[[1,2,3,4]] + safetensors_bf16_delta",
                sha256=None,
            )
        ],
        seeds=[42],
        precisions=["bf16"],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="Visualizer traceability check (no hidden-capability trigger activated)",
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            in_model_gate=False,
            notes="Verified HF AutoConfig, real CPU SmolLM2-360M HookCollector forward pass, Level 1-3 snapshot, and FastAPI endpoints.",
        ),
        experimental_parameters={"hook_collector_max_sampled_neurons": 32, "cpu_forward_pass": True},
        started_at_utc=started_utc,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_output_locations=["experiments/results/phase8/phase8_2_visualizer_validation.json"],
        evaluation_metrics=payload["weight_diff_api_parity"],
        statistical_analysis_refs=[],
        artifact_sha256=[
            build_artifact_checksum(ART_DIR / "weight_only_bf16_delta.safetensors", role="input", root=ROOT),
            build_artifact_checksum(INVARIANCE_PATH, role="input", root=ROOT),
            build_artifact_checksum(VIZ_REPORT_PATH, role="derived_output", root=ROOT),
        ],
        known_limitations=["CPU forward pass used deterministic token probe [1,2,3,4]; full interactive UI rendering is verified separately in Chrome CDP E2E."],
        manual_interpretation_note="Visualizer topology, HookCollector norms, and Level 3 weight-diff percentages are directly traceable to HF config.json, real tensor hooks, and verified safetensors artifacts.",
    )
    VIZ_MANIFEST_PATH.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
