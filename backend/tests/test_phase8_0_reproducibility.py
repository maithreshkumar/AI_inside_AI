"""Phase 8.0 Reproducibility Manifest, Schema Validation & SHA-256 Integrity Tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from research.phase8.reproducibility_schema import (
    ArtifactIntegrityError,
    ExecutionStatus,
    ModelProvenance,
    Phase8ExperimentManifest,
    ResearchClassification,
    allocate_run_dir,
    build_artifact_checksum,
    compute_file_sha256,
    generate_schema_and_baseline,
    verify_artifact_checksums,
    write_phase8_bundle,
)


def test_phase8_manifest_schema_validation_and_required_fields() -> None:
    with pytest.raises(ValidationError):
        Phase8ExperimentManifest(
            experiment_id="missing_fields_test",
            experiment_version="8.0.0",
            git_commit_hash="abc123",
            research_classification=ResearchClassification.BASELINE_SNAPSHOT,
            execution_status=ExecutionStatus.COMPLETED,
            models=[],  # invalid empty models
            hardware={},
            software_versions={},
            started_at_utc="2026-11-30T00:00:00Z",
            completed_at_utc="2026-11-30T00:00:01Z",
            known_limitations=[],  # invalid empty limitations
        )


def test_phase8_sha256_verification_and_no_overwrite_bundle(tmp_path: Path) -> None:
    sample_raw = tmp_path / "input_data.bin"
    sample_raw.write_bytes(b"deterministic-tensor-bytes-v1")
    chk = build_artifact_checksum(sample_raw, role="input")

    manifest = Phase8ExperimentManifest(
        experiment_id="unit_test_exp",
        experiment_version="8.0.0",
        git_commit_hash="UNCOMMITTED_WORKTREE",
        research_classification=ResearchClassification.ENGINEERING_EXTENSION,
        execution_status=ExecutionStatus.COMPLETED,
        models=[ModelProvenance(role="model_b", model_id="HuggingFaceTB/SmolLM2-360M-Instruct")],
        hardware={"ram_mib": 16107.9},
        software_versions={"python": "3.13.14"},
        started_at_utc="2026-11-30T00:00:00Z",
        completed_at_utc="2026-11-30T00:00:01Z",
        artifact_sha256=[chk],
        known_limitations=["Synthetic unit-test fixture."],
    )

    run_dir = allocate_run_dir(tmp_path / "runs", "unit_test_exp")
    m_path = write_phase8_bundle(
        run_dir=run_dir,
        manifest=manifest,
        raw_observations={"raw_val": [1, 2, 3]},
        derived_metrics={"mean": 2.0},
        interpretation_markdown="# Unit Test Note\nSeparates raw from derived.",
    )
    loaded = Phase8ExperimentManifest.model_validate_json(m_path.read_text(encoding="utf-8"))
    verified = verify_artifact_checksums(loaded, base_dir=Path("."))
    assert len(verified) == 4 and all(v["verified"] for v in verified)

    # Attempting to overwrite same manifest fails cleanly; allocate_run_dir generates unique sibling
    with pytest.raises(FileExistsError):
        write_phase8_bundle(
            run_dir=run_dir,
            manifest=manifest,
            raw_observations={},
            derived_metrics={},
            interpretation_markdown="overwrite attempt",
        )
    run_dir_2 = allocate_run_dir(tmp_path / "runs", "unit_test_exp")
    assert run_dir_2 != run_dir

    # Tampering input fails closed with ArtifactIntegrityError
    sample_raw.write_bytes(b"corrupted-bytes")
    with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
        verify_artifact_checksums(loaded, base_dir=Path("."))


def test_phase8_baseline_manifest_and_historical_hashes_verified() -> None:
    schema_path, baseline_path = generate_schema_and_baseline(Path("."))
    assert schema_path.is_file() and baseline_path.is_file()

    schema_obj = json.loads(schema_path.read_text(encoding="utf-8"))
    assert "artifact_sha256" in schema_obj["properties"]

    baseline = Phase8ExperimentManifest.model_validate_json(baseline_path.read_text(encoding="utf-8"))
    verified = verify_artifact_checksums(baseline, base_dir=Path("."))
    assert len(verified) >= 14
    paths = {v["path"] for v in verified}
    assert "experiments/results/phase1_summary.json" in paths
    assert "experiments/results/phase4_host_integration.json" in paths
    assert "models/phase7_host_artifacts/weight_only_bf16_delta.safetensors" in paths
    assert compute_file_sha256(Path("requirements.lock")) == baseline.software_versions["requirements_lock_sha256"]
