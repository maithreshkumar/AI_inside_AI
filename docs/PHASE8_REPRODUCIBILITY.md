# Phase 8.0 — Reproducibility Foundation & Manifest Specification

**Implementation:** [reproducibility_schema.py](file:///e:/AI%20inside%20AI/research/phase8/reproducibility_schema.py)  
**JSON Schema:** [manifest_schema.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/manifest_schema.json)  
**Baseline Snapshot:** [phase8_baseline_manifest.json](file:///e:/AI%20inside%20AI/experiments/results/phase8/phase8_baseline_manifest.json)  
**Unit Tests:** [test_phase8_0_reproducibility.py](file:///e:/AI%20inside%20AI/backend/tests/test_phase8_0_reproducibility.py)

---

## 1. Design Summary

Milestone 8.0 established a strict Pydantic v2 manifest schema (`Phase8ExperimentManifest`) and non-destructive output bundling pipeline under `research/phase8/` and `experiments/results/phase8/`:

- **No historical overwrite:** `allocate_run_dir()` allocates timestamped non-overwriting run directories unless explicitly overridden, and `write_phase8_bundle()` refuses to overwrite an existing `manifest.json` (`FileExistsError`), separating `raw_observations.json`, `derived_metrics.json`, `interpretation.md`, and `manifest.json`.
- **Cryptographic input/output verification:** `compute_file_sha256()`, `build_artifact_checksum()`, and `verify_artifact_checksums()` validate 64-hex SHA-256 digests and fail closed with `ArtifactIntegrityError` if any input or output artifact is missing or modified.
- **Full environment provenance:** `collect_environment_metadata()` records OS/Python/PyTorch/CUDA/cuDNN versions, `requirements.lock` SHA-256 (`3c148ffcaaafcdc3df7377d44b1faf927d9172ab4b2a2c266415c6d386c448ef`), GPU & RAM telemetry, and Git repository status (gracefully recording uncommitted worktree state rather than failing).
- **Separated metadata contracts:** Model provenance (`ModelProvenance`), dataset splits/hashes (`DatasetProvenance`), trigger/gate configuration (`TriggerConfiguration`), execution status (`ExecutionStatus`), and research classification (`ResearchClassification`) are explicitly typed and schema-exported to `manifest_schema.json`.

---

## 2. Historical Integrity Anchor (`phase8_baseline_manifest.json`)

Generated prior to Phase 8.1–8.2 changes, anchoring **`15`** historical files with SHA-256 digests (all Phase 1–7 JSON/markdown reports under `experiments/results/`, all 4 Phase 7 compact safetensors/manifest files under `models/phase7_host_artifacts/`, and `datasets/uspto/reconstructed/uspto_64bit_morgan_balanced.npz`). Post-implementation re-verification confirmed `0` mismatches (`15 / 15` unchanged).
