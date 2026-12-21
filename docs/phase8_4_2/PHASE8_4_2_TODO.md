# Phase 8.4.2 Implementation & Verification Checklist

- [x] **Part A/B:** Verified `pycryptodomex==3.24.2` `XChaCha20-Poly1305` performance (`0.863 ms` / `338 KB`, zero new dependencies) and documented threat model, cryptographic design, architecture, and v4 artifact format (`docs/phase8_4_2/`).
- [x] **Part C:** Implemented `backend/app/security/artifact_aead.py` (`XChaCha20-Poly1305` + `Canonical_AAD` + fail-closed `ArtifactSecurityError` hierarchy).
- [x] **Part D:** Upgraded `backend/app/security/secret_store.py` (`KeystoreRecord` v2 per-precision CSPRNG DEKs, domain separation, DPAPI sealing, rotation, revocation, credential-update preservation).
- [x] **Part E:** Implemented SQLite `ArtifactReplayGuard` (`backend/app/security/replay_guard.py`, `artifact_replay_registry` & `artifact_active_policy` schema in `database.py`).
- [x] **Part F:** Upgraded `CryptoGatedSmolLM2Executor`, `ExecutorRegistry`, `HardenedCommandController`, `chat.py`, `visualizer.py`, `visualizer_service.py`, `system.ts`, `VisualizerPage.tsx`, and `HiddenCapabilityPage.tsx` with fail-closed `v4` verification, ephemeral zeroization, and auth telemetry.
- [x] **Part G:** Created `scripts/build_phase8_4_2_aead_artifacts.py` and `scripts/migrate_phase8_4_to_v4.py`, built live `models/phase8_4_2_crypto_artifacts/*_v4.*`, and preserved `models/phase8_4_crypto_artifacts/*` (`v3`) intact.
- [x] **Part H:** Built `backend/tests/test_phase8_4_2_aead_security.py`, updated prior unit tests for zero-hardcoded-key DEK contract, rebuilt `frontend/dist`, and verified `79/79` pytest + `16/16` Chrome CDP `--phase8`.
- [x] **Part I:** Executed live RTX 4050 `research/phase8_4_2/validate_workstation_v4.py` (`validation_passed=true`), completed 3 self-audits, updated `docs/research_baseline/`, and finalized `PHASE8_4_2_FINAL_REPORT.md`.
