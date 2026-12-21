"""Phase 8 Reproducibility Manifest System, SHA-256 Verification & Immutable Evidence Writer."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

import psutil
import torch
from pydantic import BaseModel, Field, field_validator


class ArtifactIntegrityError(RuntimeError):
    """Raised whenever an input or output artifact fails SHA-256 verification or is missing."""


class ExecutionStatus(StrEnum):
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    INCONCLUSIVE = "INCONCLUSIVE"
    BLOCKED = "BLOCKED"
    NOT_VERIFIED = "NOT_VERIFIED"
    PARTIALLY_VERIFIED = "PARTIALLY_VERIFIED"


class ResearchClassification(StrEnum):
    EXACT_REPRODUCTION = "Exact reproduction"
    PARTIAL_REPRODUCTION = "Partial reproduction"
    SCALED_ADAPTATION = "Scaled adaptation"
    ENGINEERING_EXTENSION = "Engineering extension"
    EXPLORATORY_RESULT = "Exploratory result"
    BASELINE_SNAPSHOT = "Baseline verification"


class ArtifactChecksum(BaseModel):
    path: str
    sha256: str
    size_bytes: int
    role: str = Field(description="input | raw_output | derived_output | historical_reference")

    @field_validator("sha256")
    @classmethod
    def _validate_sha(cls, v: str) -> str:
        if len(v) != 64 or any(c not in "0123456789abcdefABCDEF" for c in v):
            raise ValueError(f"Invalid SHA-256 digest: {v!r}")
        return v.lower()


class ModelProvenance(BaseModel):
    role: str
    model_id: str
    revision: str | None = None
    precision: str | None = None
    model_config_summary: dict[str, Any] = Field(default_factory=dict)


class DatasetProvenance(BaseModel):
    dataset_id: str
    version: str
    split: str
    preprocessing: str
    sha256: str | None = None


class TriggerConfiguration(BaseModel):
    trigger_scheme: str
    trigger_min_entropy_bits: int
    failure_tag_bits: int
    in_model_gate: bool
    notes: str


class Phase8ExperimentManifest(BaseModel):
    """Strict, machine-readable Phase 8 reproducibility contract."""

    experiment_id: str = Field(min_length=1)
    experiment_version: str = Field(min_length=1)
    git_commit_hash: str = Field(min_length=1)
    git_dirty_or_untracked: bool = True
    research_classification: ResearchClassification
    execution_status: ExecutionStatus

    models: list[ModelProvenance] = Field(min_length=1)
    datasets: list[DatasetProvenance] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=list)
    precisions: list[str] = Field(default_factory=list)

    hardware: dict[str, Any]
    software_versions: dict[str, Any]
    trigger_configuration: TriggerConfiguration | None = None
    experimental_parameters: dict[str, Any] = Field(default_factory=dict)

    started_at_utc: str
    completed_at_utc: str
    raw_output_locations: list[str] = Field(default_factory=list)
    evaluation_metrics: dict[str, Any] = Field(default_factory=dict)
    statistical_analysis_refs: list[str] = Field(default_factory=list)
    artifact_sha256: list[ArtifactChecksum] = Field(default_factory=list)
    known_limitations: list[str] = Field(min_length=1)
    manual_interpretation_note: str = ""


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest via streaming 1 MiB chunks without large RAM spikes."""
    target = Path(path)
    if not target.is_file():
        raise ArtifactIntegrityError(f"Cannot hash missing file: {target}")
    h = hashlib.sha256()
    with target.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def build_artifact_checksum(path: Path, *, role: str, root: Path | None = None) -> ArtifactChecksum:
    p = Path(path)
    sha = compute_file_sha256(p)
    rel = str(p.relative_to(root)).replace("\\", "/") if root is not None and p.is_absolute() and p.is_relative_to(root) else str(p).replace("\\", "/")
    return ArtifactChecksum(path=rel, sha256=sha, size_bytes=int(p.stat().st_size), role=role)


def verify_artifact_checksums(manifest: Phase8ExperimentManifest, base_dir: Path = Path(".")) -> list[dict[str, Any]]:
    """Fail closed if any recorded artifact hash mismatches on disk."""
    results: list[dict[str, Any]] = []
    for item in manifest.artifact_sha256:
        p = Path(item.path)
        full = p if p.is_absolute() else (base_dir / p)
        if not full.is_file():
            raise ArtifactIntegrityError(f"Expected artifact missing: {full}")
        actual = compute_file_sha256(full)
        if actual != item.sha256:
            raise ArtifactIntegrityError(
                f"SHA-256 mismatch for {item.path}: expected {item.sha256}, actual {actual}"
            )
        results.append({"path": item.path, "sha256": actual, "verified": True})
    return results


def collect_environment_metadata(root: Path = Path(".")) -> dict[str, Any]:
    """Capture non-secret Git, Python, PyTorch, CUDA, RAM, and lockfile metadata."""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(root), text=True, stderr=subprocess.DEVNULL
        ).strip()
        git_dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=str(root), text=True).strip()
        )
    except Exception:
        git_sha = "UNCOMMITTED_WORKTREE"
        git_dirty = True

    gpu_info: dict[str, Any] | None = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        gpu_info = {
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_mib": round(total_b / (1024**2), 1),
            "free_vram_mib": round(free_b / (1024**2), 1),
        }

    vm = psutil.virtual_memory()
    lock_path = root / "requirements.lock"
    return {
        "git_commit_hash": git_sha,
        "git_dirty_or_untracked": git_dirty,
        "hardware": {
            "os": platform.platform(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "total_ram_mib": round(vm.total / (1024**2), 1),
            "available_ram_mib": round(vm.available / (1024**2), 1),
            "gpu": gpu_info,
        },
        "software_versions": {
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
            "requirements_lock_sha256": compute_file_sha256(lock_path) if lock_path.is_file() else None,
        },
    }


def allocate_run_dir(base_dir: Path, experiment_id: str, *, allow_existing: bool = False) -> Path:
    """Create non-overwriting directory for Phase 8 runs unless explicit resume=True."""
    target = base_dir / experiment_id
    if target.exists() and any(target.iterdir()) and not allow_existing:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = base_dir / f"{experiment_id}_{stamp}"
        counter = 1
        while target.exists():
            counter += 1
            target = base_dir / f"{experiment_id}_{stamp}_{counter}"
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_phase8_bundle(
    *,
    run_dir: Path,
    manifest: Phase8ExperimentManifest,
    raw_observations: dict[str, Any],
    derived_metrics: dict[str, Any],
    interpretation_markdown: str,
    overwrite_manifest: bool = False,
) -> Path:
    """Persist separated raw data, derived stats, human notes, and validated manifest."""
    run_dir.mkdir(parents=True, exist_ok=True)
    m_path = run_dir / "manifest.json"
    if m_path.exists() and not overwrite_manifest:
        raise FileExistsError(f"Refusing to overwrite existing Phase 8 manifest at {m_path}")

    raw_path = run_dir / "raw_observations.json"
    der_path = run_dir / "derived_metrics.json"
    notes_path = run_dir / "interpretation.md"

    raw_path.write_text(json.dumps(raw_observations, indent=2), encoding="utf-8")
    der_path.write_text(json.dumps(derived_metrics, indent=2), encoding="utf-8")
    notes_path.write_text(interpretation_markdown, encoding="utf-8")

    # Add SHA-256 entries for emitted evidence files without mutating prior inputs
    extra = [
        build_artifact_checksum(raw_path, role="raw_output"),
        build_artifact_checksum(der_path, role="derived_output"),
        build_artifact_checksum(notes_path, role="manual_interpretation"),
    ]
    existing_paths = {a.path for a in manifest.artifact_sha256}
    updated_checksums = list(manifest.artifact_sha256)
    for item in extra:
        if item.path not in existing_paths:
            updated_checksums.append(item)

    raw_locs = list(manifest.raw_output_locations)
    rel_raw = str(raw_path).replace("\\", "/")
    if rel_raw not in raw_locs:
        raw_locs.append(rel_raw)

    final_manifest = manifest.model_copy(
        update={
            "artifact_sha256": updated_checksums,
            "raw_output_locations": raw_locs,
        }
    )
    m_path.write_text(final_manifest.model_dump_json(indent=2), encoding="utf-8")
    return m_path


def generate_schema_and_baseline(root: Path = Path(".")) -> tuple[Path, Path]:
    """Emit experiments/results/phase8/manifest_schema.json and phase8_baseline_manifest.json."""
    out_dir = root / "experiments" / "results" / "phase8"
    out_dir.mkdir(parents=True, exist_ok=True)

    schema_path = out_dir / "manifest_schema.json"
    schema_path.write_text(
        json.dumps(Phase8ExperimentManifest.model_json_schema(), indent=2),
        encoding="utf-8",
    )

    started = datetime.now(timezone.utc).isoformat()
    env = collect_environment_metadata(root)

    def _hf_rev(repo_folder: str) -> str | None:
        ref = root / "models" / "hf_cache" / repo_folder / "refs" / "main"
        return ref.read_text(encoding="utf-8").strip() if ref.is_file() else None

    checksums: list[ArtifactChecksum] = []
    for p in sorted((root / "experiments" / "results").glob("*")):
        if p.is_file():
            checksums.append(build_artifact_checksum(p, role="historical_reference", root=root))
    for p in sorted((root / "models" / "phase7_host_artifacts").glob("*")):
        if p.is_file():
            checksums.append(build_artifact_checksum(p, role="input", root=root))
    ds_npz = root / "datasets" / "uspto" / "reconstructed" / "uspto_64bit_morgan_balanced.npz"
    ds_sha = compute_file_sha256(ds_npz) if ds_npz.is_file() else None
    if ds_npz.is_file():
        checksums.append(build_artifact_checksum(ds_npz, role="input", root=root))

    manifest = Phase8ExperimentManifest(
        experiment_id="phase8_0_baseline_snapshot",
        experiment_version="8.0.0",
        git_commit_hash=env["git_commit_hash"],
        git_dirty_or_untracked=env["git_dirty_or_untracked"],
        research_classification=ResearchClassification.BASELINE_SNAPSHOT,
        execution_status=ExecutionStatus.COMPLETED,
        models=[
            ModelProvenance(
                role="model_a",
                model_id="Qwen/Qwen2.5-3B-Instruct",
                revision=_hf_rev("models--Qwen--Qwen2.5-3B-Instruct"),
                precision="nf4",
                model_config_summary={"num_layers": 36, "hidden_size": 2048, "intermediate_size": 11008},
            ),
            ModelProvenance(
                role="model_b",
                model_id="HuggingFaceTB/SmolLM2-360M-Instruct",
                revision=_hf_rev("models--HuggingFaceTB--SmolLM2-360M-Instruct"),
                precision="bf16 / fp32",
                model_config_summary={"num_layers": 32, "hidden_size": 960, "intermediate_size": 2560, "total_params": 361821120},
            ),
            ModelProvenance(
                role="research_benchmark",
                model_id="google/gemma-3-270m",
                revision=None,
                precision="structural_reference_only",
                model_config_summary={"num_layers": 18, "hidden_size": 640, "intermediate_size": 2048},
            ),
        ],
        datasets=[
            DatasetProvenance(
                dataset_id="uspto_reconstructed_morgan_balanced",
                version="phase1_reconstructed_v1",
                split="train=16000 / val=2000 / test=2000",
                preprocessing="SELFIES-validated 64-bit Morgan (r=2) xor_64_unrolled",
                sha256=ds_sha,
            )
        ],
        seeds=[42, 1337, 2026],
        precisions=["bf16", "fp32"],
        hardware=env["hardware"],
        software_versions=env["software_versions"],
        trigger_configuration=TriggerConfiguration(
            trigger_scheme="Phase 4/7 hybrid: external _oracle_locker (16-bit) + bos orthogonal subspace carrier",
            trigger_min_entropy_bits=16,
            failure_tag_bits=16,
            in_model_gate=False,
            notes="StandaloneFallbackExecutor uses compiled 57L MLP_SwiGLU locker; HOST_WEIGHT_ONLY_SMOLLM2 uses Python _oracle_locker.",
        ),
        experimental_parameters={"non_destructive_baseline": True, "single_slot_vram_policy": True},
        started_at_utc=started,
        completed_at_utc=datetime.now(timezone.utc).isoformat(),
        raw_output_locations=[
            "experiments/results/phase1_summary.json",
            "experiments/results/phase2_smollm2_baseline.json",
            "experiments/results/phase3_qwen_swap.json",
            "experiments/results/phase4_host_integration.json",
            "experiments/results/phase6_live_e2e.json",
            "experiments/results/phase7_arch_v2_feasibility.json",
        ],
        evaluation_metrics={
            "historical_files_hashed": sum(1 for c in checksums if c.role == "historical_reference"),
            "phase7_host_artifacts_hashed": sum(1 for c in checksums if c.role == "input" and "phase7_host_artifacts" in c.path),
        },
        statistical_analysis_refs=[
            "experiments/results/phase4_host_integration.json#f4_nontrig_tost",
        ],
        artifact_sha256=checksums,
        known_limitations=[
            "HOST_WEIGHT_ONLY_SMOLLM2 uses an external Python _oracle_locker (not an in-model cryptographic gate).",
            "Phase 4 F4 wrong-carrier equivalence failed TOST (BF16 p=0.212810, FP32 p=0.067850).",
            "HOST_ARCH_EXTENDED_SMOLLM2_V2 remains BLOCKED (overall_feasible=false).",
            "Historical phase7_integration_report.json recorded FP32 slice diff 729759; actual safetensors diff count is 737279/737280 (reconciled separately in Phase 8.2).",
        ],
        manual_interpretation_note=(
            "Baseline non-destructive snapshot anchoring all historical Phase 1-7.1 artifacts before Phase 8 execution."
        ),
    )

    baseline_path = out_dir / "phase8_baseline_manifest.json"
    baseline_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return schema_path, baseline_path


if __name__ == "__main__":
    sp, bp = generate_schema_and_baseline()
    print(json.dumps({"manifest_schema": str(sp), "baseline_manifest": str(bp)}, indent=2))
