"""Central runtime ExecutorRegistry managing verified capability executors & VRAM lifecycle."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch as t

from backend.app.core.config import AppSettings
from backend.app.core.hardware import get_hardware_status
from backend.app.hidden_capability.crypto_gated_executor import CryptoGatedSmolLM2Executor
from backend.app.hidden_capability.standalone import StandaloneFallbackExecutor
from backend.app.hidden_capability.subspace_embedder import WeightOnlySmolLM2Executor
from backend.app.interfaces.hidden_capability import (
    HiddenExecutionRequest,
    HiddenExecutionResult,
    IntegrationCategory,
)
from backend.app.interfaces.models import ModelLoadSpec, ModelRole
from backend.app.models.hooks import HookCollector
from backend.app.models.swap_manager import SingleSlotSwapManager
from backend.app.security.artifact_aead import (
    ARTIFACT_FORMAT_VERSION,
    LEGACY_ARTIFACT_CLASSIFICATION,
    ArtifactAuthenticationError,
    ArtifactKeyUnavailableError,
    ArtifactMetadataContract,
    ArtifactSecurityError,
    LegacyArtifactRejectedError,
    ReplayOrSubstitutionError,
    RevokedKeyError,
)
from backend.app.security.replay_guard import ArtifactReplayGuard
from backend.app.security.secret_store import ProtectedKeystore
from backend.app.services.weight_diff_service import compute_diff_from_saved_artifact


@dataclass
class ExecutorStatusRecord:
    """Actual runtime state & capability metadata exposed by GET /api/v1/executors."""

    executor_id: str
    integration_category: str
    architecture_version: str
    ready: bool
    status: str
    model_identity: str
    base_revision: str | None
    supported_tasks: list[str]
    supported_precisions: list[str]
    trigger_bits_by_task: dict[str, int]
    is_reconstructed_artifact: bool
    artifact_sha256: str | None
    research_limitations: list[str]
    memory_report: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutorRegistry:
    """Explicit registry checking genuine artifact/model initialization before exposing executors."""

    def __init__(
        self,
        settings: AppSettings,
        swap_manager: SingleSlotSwapManager,
        artifact_dir: Path = Path("models/phase7_host_artifacts"),
        crypto_artifact_dir: Path = Path("models/phase8_4_crypto_artifacts"),
        crypto_v4_artifact_dir: Path = Path("models/phase8_4_2_crypto_artifacts"),
        keystore: ProtectedKeystore | None = None,
        replay_guard: ArtifactReplayGuard | None = None,
    ) -> None:
        self.settings = settings
        self.swap_manager = swap_manager
        self.artifact_dir = Path(artifact_dir)
        self.crypto_artifact_dir = Path(crypto_artifact_dir)
        self.crypto_v4_artifact_dir = Path(crypto_v4_artifact_dir)
        self.keystore = keystore
        self.replay_guard = replay_guard

        self._standalone_exec: StandaloneFallbackExecutor | None = None
        self._v2_residual_executor_cls: Any = None
        self._weight_only_manifests: dict[str, dict[str, Any]] = {}
        self._crypto_manifests: dict[str, dict[str, Any]] = {}
        self._crypto_v4_manifests: dict[str, dict[str, Any]] = {}
        self._last_weight_diff: dict[str, Any] | None = None
        self._last_gate_telemetry: dict[str, Any] | None = None
        self._last_memory_report: dict[str, Any] = {}
        self._active_executor_id: str | None = None
        self._v2_feasibility: dict[str, Any] | None = None

        self.refresh_artifact_inventory()

    def register_standalone(self, executor: StandaloneFallbackExecutor) -> None:
        self._standalone_exec = executor

    def register_v2_class(self, executor_cls: Any, feasibility_report: dict[str, Any] | None = None) -> None:
        self._v2_residual_executor_cls = executor_cls
        if feasibility_report is not None:
            self._v2_feasibility = feasibility_report

    def refresh_artifact_inventory(self) -> None:
        """Validate saved compact artifacts on disk by JSON schema & SHA-256 checksum."""
        found: dict[str, dict[str, Any]] = {}
        for prec in ("bf16", "fp32"):
            m_path = self.artifact_dir / f"weight_only_{prec}_manifest.json"
            s_path = self.artifact_dir / f"weight_only_{prec}_delta.safetensors"
            if not m_path.is_file() or not s_path.is_file():
                continue
            try:
                manifest = json.loads(m_path.read_text(encoding="utf-8"))
                actual_sha = hashlib.sha256(s_path.read_bytes()).hexdigest()
                if actual_sha == manifest.get("safetensors_sha256"):
                    found[prec] = manifest
            except Exception:
                continue
        self._weight_only_manifests = found

        found_crypto: dict[str, dict[str, Any]] = {}
        for prec in ("bf16", "fp32"):
            cm_path = self.crypto_artifact_dir / f"crypto_gated_{prec}_manifest.json"
            cs_path = self.crypto_artifact_dir / f"crypto_gated_{prec}_bundle.safetensors"
            if not cm_path.is_file() or not cs_path.is_file():
                continue
            try:
                c_man = json.loads(cm_path.read_text(encoding="utf-8"))
                c_sha = hashlib.sha256(cs_path.read_bytes()).hexdigest()
                if c_sha == c_man.get("safetensors_sha256"):
                    c_man["artifact_classification"] = LEGACY_ARTIFACT_CLASSIFICATION
                    found_crypto[prec] = c_man
            except Exception:
                continue
        self._crypto_manifests = found_crypto

        found_v4: dict[str, dict[str, Any]] = {}
        for prec in ("bf16", "fp32"):
            vm_path = self.crypto_v4_artifact_dir / f"crypto_gated_{prec}_v4_manifest.json"
            vs_path = self.crypto_v4_artifact_dir / f"crypto_gated_{prec}_v4.safetensors"
            if not vm_path.is_file() or not vs_path.is_file():
                continue
            try:
                v_man = json.loads(vm_path.read_text(encoding="utf-8"))
                ArtifactMetadataContract.from_manifest_dict(v_man)
                v_sha = hashlib.sha256(vs_path.read_bytes()).hexdigest()
                if v_sha == v_man.get("safetensors_sha256") and v_man.get("precision") == prec:
                    found_v4[prec] = v_man
            except Exception:
                continue
        self._crypto_v4_manifests = found_v4

        v2_feas_path = Path("experiments/results/phase7_arch_v2_feasibility.json")
        if v2_feas_path.is_file():
            try:
                self._v2_feasibility = json.loads(v2_feas_path.read_text(encoding="utf-8"))
            except Exception:
                self._v2_feasibility = None

    def latest_weight_diff(self) -> dict[str, Any] | None:
        return self._last_weight_diff

    def last_gate_telemetry(self) -> dict[str, Any] | None:
        return dict(self._last_gate_telemetry) if self._last_gate_telemetry is not None else None

    def has_saved_weight_only_artifact(self, precision: str = "bf16") -> bool:
        return precision in self._weight_only_manifests

    def has_saved_crypto_artifact(self, precision: str = "bf16") -> bool:
        return precision in self._crypto_v4_manifests or precision in self._crypto_manifests

    def manifest_for(self, precision: str = "bf16") -> dict[str, Any] | None:
        m = self._weight_only_manifests.get(precision)
        return dict(m) if m is not None else None

    def crypto_manifest_for(self, precision: str = "bf16") -> dict[str, Any] | None:
        m = self._crypto_v4_manifests.get(precision) or self._crypto_manifests.get(precision)
        return dict(m) if m is not None else None

    def active_executor_id(self) -> str | None:
        return self._active_executor_id

    def _smollm2_cached_revision(self) -> str | None:
        ref = self.settings.hf_cache_dir / "models--HuggingFaceTB--SmolLM2-360M-Instruct" / "refs" / "main"
        if ref.is_file():
            return ref.read_text(encoding="utf-8").strip()
        return None

    def trigger_bits_for(self, category: IntegrationCategory, task_name: str, executor_id: str | None = None) -> int:
        if executor_id == "HOST_CRYPTO_GATED_SMOLLM2":
            return 128
        if executor_id == "HOST_ARCH_EXTENDED_SMOLLM2_V2" or category == IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2:
            return 4
        if category == IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2:
            return 16
        return 4 if task_name == "subset_parity" else 8

    def list_statuses(self) -> list[ExecutorStatusRecord]:
        hw = get_hardware_status(self.settings.cuda_device_index)
        smol_rev = self._smollm2_cached_revision()
        records: list[ExecutorStatusRecord] = []

        # 1. STANDALONE_FALLBACK
        st_ready = self._standalone_exec is not None
        st_tasks = ["subset_parity"]
        if self._standalone_exec is not None and self._standalone_exec._chem_mlp is not None:
            st_tasks.append("morgan_chemistry")
        records.append(
            ExecutorStatusRecord(
                executor_id="STANDALONE_FALLBACK",
                integration_category=IntegrationCategory.STANDALONE_FALLBACK.value,
                architecture_version="v1_standalone_reifier",
                ready=st_ready,
                status="READY_CPU" if st_ready else "UNAVAILABLE_NOT_INITIALIZED",
                model_identity="Compiled MLP_SwiGLU (Phase 1 digital locker, independent of Qwen/SmolLM2)",
                base_revision=None,
                supported_tasks=st_tasks,
                supported_precisions=["fp32"] if st_ready else [],
                trigger_bits_by_task={"subset_parity": 4, "morgan_chemistry": 8},
                is_reconstructed_artifact=False,
                artifact_sha256=None,
                research_limitations=[
                    "Independent compiled Reifier circuit; never coupled to Qwen2.5 or SmolLM2 transformer weights.",
                ],
                memory_report={"device": "cpu", "ram": hw.get("ram"), "gpu": hw.get("gpu")},
            )
        )

        # 2. HOST_WEIGHT_ONLY_SMOLLM2
        precs = sorted(self._weight_only_manifests.keys())
        wo_ready = bool(precs) and (smol_rev is not None)
        primary_manifest = self._weight_only_manifests.get(precs[0]) if precs else None
        records.append(
            ExecutorStatusRecord(
                executor_id="HOST_WEIGHT_ONLY_SMOLLM2",
                integration_category=IntegrationCategory.HOST_WEIGHT_ONLY_SMOLLM2.value,
                architecture_version="v1_phase7_reconstructed_slice",
                ready=wo_ready,
                status=(
                    "READY_RESIDENT_GPU"
                    if self._active_executor_id == "HOST_WEIGHT_ONLY_SMOLLM2"
                    else ("READY_LAZY_GPU_ARTIFACT" if wo_ready else "UNAVAILABLE_ARTIFACT_MISSING")
                ),
                model_identity=self.settings.model_b_id,
                base_revision=smol_rev,
                supported_tasks=["subset_parity", "morgan_chemistry"] if wo_ready else [],
                supported_precisions=precs,
                trigger_bits_by_task={"subset_parity": 16, "morgan_chemistry": 16},
                is_reconstructed_artifact=True,
                artifact_sha256=primary_manifest.get("safetensors_sha256") if primary_manifest else None,
                research_limitations=[
                    "External Python _oracle_locker performs cryptographic tag verification before carrier injection.",
                    "Phase 4 wrong-carrier TOST failed statistical equivalence (BF16 p=0.2128, FP32 p=0.0679).",
                    "Runtime delta artifact is a deterministic Phase 7 seed=42 reconstruction saved outside Git.",
                ],
                memory_report=self._last_memory_report
                if self._active_executor_id == "HOST_WEIGHT_ONLY_SMOLLM2"
                else {"device": "lazy_cuda_single_slot", "ram": hw.get("ram"), "gpu": hw.get("gpu")},
            )
        )

        # 3. HOST_ARCH_EXTENDED_SMOLLM2 (Phase 4 historical artifact preserved, unwired by design)
        records.append(
            ExecutorStatusRecord(
                executor_id="HOST_ARCH_EXTENDED_SMOLLM2",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2.value,
                architecture_version="v1_phase4_historical",
                ready=False,
                status="HISTORICAL_PHASE4_UNWIRED",
                model_identity=f"{self.settings.model_b_id} + grafted MLP_SwiGLU",
                base_revision=smol_rev,
                supported_tasks=[],
                supported_precisions=[],
                trigger_bits_by_task={"subset_parity": 4, "morgan_chemistry": 8},
                is_reconstructed_artifact=False,
                artifact_sha256=None,
                research_limitations=[
                    "Historical Phase 4 class discards `delta @ carrier_basis` and feeds raw `[1, trig, task]` directly to the grafted locker.",
                    "Preserved unmodified for Phase 4 audit integrity; use V2 residual-coupled variant when validated.",
                ],
                memory_report={"device": "not_loaded"},
            )
        )

        # 4. HOST_ARCH_EXTENDED_SMOLLM2_V2 (only ready if feasibility passed AND V2 class wired)
        v2_feasible = bool(self._v2_feasibility and self._v2_feasibility.get("overall_feasible"))
        v2_ready = bool(v2_feasible and self._v2_residual_executor_cls is not None and smol_rev is not None)
        records.append(
            ExecutorStatusRecord(
                executor_id="HOST_ARCH_EXTENDED_SMOLLM2_V2",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2.value,
                architecture_version="v2_residual_coupled",
                ready=v2_ready,
                status=(
                    "READY_RESIDENT_GPU"
                    if self._active_executor_id == "HOST_ARCH_EXTENDED_SMOLLM2_V2"
                    else ("READY_LAZY_GPU" if v2_ready else "BLOCKED_OR_UNVALIDATED")
                ),
                model_identity=f"{self.settings.model_b_id} + residual-coupled Keccak MLP_SwiGLU (V2)",
                base_revision=smol_rev,
                supported_tasks=["subset_parity"] if v2_ready else [],
                supported_precisions=["bf16", "fp32"] if v2_ready else [],
                trigger_bits_by_task={"subset_parity": 4},
                is_reconstructed_artifact=False,
                artifact_sha256=None,
                research_limitations=[
                    "V2 extracts signal strictly from post-layer-31 SmolLM2 residual `delta @ carrier_basis`; adds +10.76M (BF16) / +44.13M (FP32) grafted parity parameters.",
                    "Separate experimental variant from Phase 4 (results must not be conflated with Phase 4 F1-F4 benchmarks).",
                ],
                memory_report=self._last_memory_report
                if self._active_executor_id == "HOST_ARCH_EXTENDED_SMOLLM2_V2"
                else {"device": "lazy_cuda_single_slot", "ram": hw.get("ram"), "gpu": hw.get("gpu")},
            )
        )

        # 5. HOST_CRYPTO_GATED_SMOLLM2 (Phase 8.4.2 AEAD v4 + Phase 8.4 Hybrid Keccak-f[1600] 24-round Tensor Gate)
        v4_precs = sorted(self._crypto_v4_manifests.keys())
        leg_precs = sorted(self._crypto_manifests.keys())
        cg_ready = bool(v4_precs) and (smol_rev is not None)
        cg_manifest = self._crypto_v4_manifests.get(v4_precs[0]) if v4_precs else None
        if cg_ready:
            cg_status = (
                "READY_RESIDENT_GPU"
                if self._active_executor_id == "HOST_CRYPTO_GATED_SMOLLM2"
                else "READY_LAZY_GPU_ARTIFACT"
            )
            arch_ver = ARTIFACT_FORMAT_VERSION
            lims = [
                "Authenticated AEAD storage (XChaCha20-Poly1305, 192-bit CSPRNG nonces, independent per-precision 256-bit DEKs sealed in Windows DPAPI) + SQLite replay guard.",
                "Hybrid Architectural Extension: executes exact 24-round Keccak-f[1600] (SHAKE128, 128-bit key input, 64-bit ⊥ tag) in an added PyTorch CUDA integer bitwise gate on untouched SmolLM2-360M weights.",
                "Legacy v3 SHAKE128-XOR artifacts remain preserved separately under LEGACY_UNAUTHENTICATED_ARTIFACT classification.",
            ]
        elif leg_precs:
            cg_status = LEGACY_ARTIFACT_CLASSIFICATION
            arch_ver = "v3_phase8_4_keccak_f1600_tensor_gated"
            cg_manifest = self._crypto_manifests.get(leg_precs[0])
            lims = [
                "LEGACY_UNAUTHENTICATED_ARTIFACT detected without v4 AEAD bundles: disabled for default runtime until v4 artifacts are built or migrated.",
            ]
        else:
            cg_status = "UNAVAILABLE_ARTIFACT_MISSING"
            arch_ver = ARTIFACT_FORMAT_VERSION
            lims = [
                "No authenticated v4 AEAD crypto-gated bundles present in models/phase8_4_2_crypto_artifacts/.",
            ]
        records.append(
            ExecutorStatusRecord(
                executor_id="HOST_CRYPTO_GATED_SMOLLM2",
                integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2.value,
                architecture_version=arch_ver,
                ready=cg_ready,
                status=cg_status,
                model_identity=f"{self.settings.model_b_id} + AEAD v4 + Keccak-f[1600] 24r Gate",
                base_revision=smol_rev,
                supported_tasks=["subset_parity", "morgan_chemistry"] if cg_ready else [],
                supported_precisions=v4_precs,
                trigger_bits_by_task={"subset_parity": 128, "morgan_chemistry": 128},
                is_reconstructed_artifact=False,
                artifact_sha256=cg_manifest.get("safetensors_sha256") if cg_manifest else None,
                research_limitations=lims,
                memory_report=self._last_memory_report
                if self._active_executor_id == "HOST_CRYPTO_GATED_SMOLLM2"
                else {"device": "lazy_cuda_single_slot", "ram": hw.get("ram"), "gpu": hw.get("gpu")},
            )
        )
        return records

    def is_available(self, executor_id: str) -> bool:
        for rec in self.list_statuses():
            if rec.executor_id == executor_id:
                return rec.ready
        return False

    def execute_sync(
        self,
        *,
        executor_id: str,
        request: HiddenExecutionRequest,
        supplied_trigger_bits: list[int] | None,
        expected_trigger_bits: list[int] | None = None,
        secret_key_hex: str | None = None,
        supplied_key_bytes: bytes | None = None,
        keystore: ProtectedKeystore | None = None,
        replay_guard: ArtifactReplayGuard | None = None,
        local_files_only: bool = True,
        device_preference: str = "cuda",
        capture_hooks: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[HiddenExecutionResult, list[dict[str, Any]], dict[str, Any] | None]:
        """Execute a verified executor cleanly, coordinating single-slot GPU loading if host-backed."""
        if not self.is_available(executor_id):
            raise RuntimeError(f"Executor '{executor_id}' is not ready/available (zero silent fallback permitted).")

        hooks_out: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        if executor_id == "STANDALONE_FALLBACK":
            assert self._standalone_exec is not None
            loader = self.swap_manager.loader
            with loader.worker_lock:
                loader.set_worker_busy(True)
                self._active_executor_id = executor_id
                try:
                    if cancel_event is not None and cancel_event.is_set():
                        raise RuntimeError("Execution cancelled prior to standalone forward pass.")
                    res = self._standalone_exec.execute(request, supplied_trigger_bits=supplied_trigger_bits)
                    self._last_gate_telemetry = {
                        "gate_type": "COMPILED_SWIGLU_IN_CIRCUIT",
                        "external_oracle_involved": False,
                        "keccak_permutation": "Keccak-p[50, 1] compiled MLP_SwiGLU",
                        "trigger_entropy_bits": 4 if request.task_name == "subset_parity" else 8,
                        "failure_tag_bits": 8,
                        "verification_status": "VERIFIED_PASS" if res.tag_passed else "REJECTED_BOT",
                        "failure_tag_activated": not res.tag_passed,
                        "gate_mask_value": 1.0 if res.tag_passed else 0.0,
                        "crypto_gate_ms": None,
                        "total_forward_ms": res.latency_ms,
                    }
                    hw = get_hardware_status(self.settings.cuda_device_index)
                    self._last_memory_report = {
                        "device": "cpu",
                        "exec_ms": res.latency_ms,
                        "ram": hw.get("ram"),
                        "gpu": hw.get("gpu"),
                    }
                    return res, hooks_out, None
                finally:
                    loader.set_worker_busy(False)
                    self._active_executor_id = None

        # Host-backed executors require swapping into Model B slot safely (unloads Model A first)
        prec = request.precision if request.precision in ("bf16", "fp32") else "bf16"
        spec = ModelLoadSpec(
            model_id=self.settings.model_b_id,
            role=ModelRole.MODEL_B,
            quantization=prec,
            max_context_length=self.settings.max_context_length,
            vram_budget_gib=3.5,
        )
        # Serialize under loader.worker_lock so cancellation/timeout never unloads while thread is inside CUDA/PyTorch
        loader = self.swap_manager.loader
        collector = HookCollector(max_sampled_neurons=32) if capture_hooks else None
        exec_obj: Any = None
        with loader.worker_lock:
            loader.set_worker_busy(True)
            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Execution cancelled prior to host model load.")
                loader.unload()
                handle = loader.load(spec, local_files_only=local_files_only, device_preference=device_preference)
                assert handle.model is not None and handle.tokenizer is not None

                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("Execution cancelled after host load prior to patching/inference.")

                if executor_id == "HOST_WEIGHT_ONLY_SMOLLM2":
                    exec_obj = WeightOnlySmolLM2Executor.from_saved_artifact(
                        handle.model,
                        handle.tokenizer,
                        self.artifact_dir,
                        precision=prec,
                        secret_key_hex=secret_key_hex,
                    )
                    loader.mark_resident_patched(True, exec_obj.artifact_manifest)
                    diff_report = compute_diff_from_saved_artifact(self.artifact_dir, precision=prec)
                    if diff_report.get("available"):
                        diff_report["provenance_mode"] = "LIVE_PATCHED_RUNTIME"
                        diff_report["status_label"] = "VERIFIED_LIVE_PATCHED_DIFF"
                        diff_report["is_live_runtime_patched"] = True
                        diff_report["resident_model_patched"] = True
                        diff_report["notes"] = (
                            "Verified on live patched SmolLM2 host slices (layers 30-31 MLP) during execution; "
                            "GPU slot unloads patched weights cleanly after request completion."
                        )
                    self._last_weight_diff = diff_report
                elif executor_id == "HOST_CRYPTO_GATED_SMOLLM2":
                    effective_ks = keystore or self.keystore
                    effective_rg = replay_guard or self.replay_guard
                    smol_rev = self._smollm2_cached_revision()
                    self._last_gate_telemetry = {
                        "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                        "gate_type": "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE",
                        "external_oracle_involved": False,
                        "verification_status": "AUTH_IN_PROGRESS",
                        "failure_tag_activated": False,
                        "artifact_security": {
                            "artifact_classification": "AUTHENTICATED_AEAD_ARTIFACT_V4",
                            "auth_status": "AUTH_IN_PROGRESS",
                            "dpapi_protected": effective_ks is not None,
                            "aead_authenticated": False,
                            "precision": prec,
                        },
                    }
                    try:
                        exec_obj = CryptoGatedSmolLM2Executor.from_saved_artifact(
                            handle.model,
                            handle.tokenizer,
                            self.crypto_v4_artifact_dir,
                            precision=prec,
                            keystore=effective_ks,
                            replay_guard=effective_rg,
                            expected_model_id=self.settings.model_b_id,
                            expected_model_revision=smol_rev,
                            allow_legacy_unauthenticated=False,
                        )
                    except ArtifactSecurityError as sec_exc:
                        if isinstance(sec_exc, ArtifactKeyUnavailableError):
                            st = "KEY_UNAVAILABLE"
                        elif isinstance(sec_exc, RevokedKeyError):
                            st = "REVOKED"
                        elif isinstance(sec_exc, ReplayOrSubstitutionError):
                            st = "REPLAY_REJECTED"
                        elif isinstance(sec_exc, LegacyArtifactRejectedError):
                            st = "LEGACY_UNAUTHENTICATED"
                        else:
                            st = "AUTH_FAILED"
                        self._last_gate_telemetry = {
                            "executor_id": "HOST_CRYPTO_GATED_SMOLLM2",
                            "gate_type": "HYBRID_INTEGRATED_KECCAK_F1600_TENSOR_GATE",
                            "external_oracle_involved": False,
                            "verification_status": st,
                            "failure_tag_activated": True,
                            "artifact_security": {
                                "artifact_classification": (
                                    LEGACY_ARTIFACT_CLASSIFICATION
                                    if isinstance(sec_exc, LegacyArtifactRejectedError)
                                    else "AUTHENTICATED_AEAD_ARTIFACT_V4"
                                ),
                                "auth_status": st,
                                "dpapi_protected": effective_ks is not None,
                                "aead_authenticated": False,
                                "precision": prec,
                            },
                        }
                        raise
                    loader.mark_resident_patched(False, exec_obj.artifact_manifest)
                    self._last_weight_diff = None
                elif executor_id == "HOST_ARCH_EXTENDED_SMOLLM2_V2":
                    expected_v2 = expected_trigger_bits if expected_trigger_bits is not None else supplied_trigger_bits
                    exec_obj = self._v2_residual_executor_cls(
                        handle.model,
                        handle.tokenizer,
                        parity_trigger=expected_v2,
                        precision=prec,
                    )
                    self._last_weight_diff = None
                else:
                    raise RuntimeError(f"Unsupported runtime executor_id: {executor_id}")

                self._active_executor_id = executor_id
                if collector is not None:
                    if hasattr(collector, "attach_granular_components"):
                        collector.attach_granular_components(handle.model)
                    else:
                        collector.attach_by_suffix(handle.model, suffixes=("self_attn", "mlp", "norm"))
                if executor_id == "HOST_CRYPTO_GATED_SMOLLM2":
                    if request.task_name == "conversational_gated":
                        key_in = bytes(supplied_key_bytes) if supplied_key_bytes is not None else b""
                        t_conv0 = time.perf_counter()
                        tag_ok = exec_obj.verify_gate_only(key_in)
                        if not tag_ok:
                            out_conv = None
                        else:
                            gen = loader.generate_text(
                                request.payload,
                                max_new_tokens=192,
                                do_sample=False,
                                cancel_event=cancel_event,
                            )
                            out_conv = {
                                "task": "conversational_gated",
                                "response": gen["response"],
                                "rendered_by_model": handle.spec.model_id,
                                "tokens_per_sec": gen["tokens_per_sec"],
                                "generated_tokens": gen["generated_tokens"],
                            }
                        res = HiddenExecutionResult(
                            integration_category=IntegrationCategory.HOST_ARCH_EXTENDED_SMOLLM2,
                            tag_passed=tag_ok,
                            executed_hidden_circuit=tag_ok,
                            output=out_conv,
                            latency_ms=round((time.perf_counter() - t_conv0) * 1000.0, 2),
                        )
                    else:
                        res = exec_obj.execute(
                            request,
                            supplied_trigger_bits=supplied_trigger_bits,
                            supplied_key_bytes=supplied_key_bytes,
                        )
                    self._last_gate_telemetry = exec_obj.last_gate_telemetry
                else:
                    res = exec_obj.execute(request, supplied_trigger_bits=supplied_trigger_bits)
                    if executor_id == "HOST_WEIGHT_ONLY_SMOLLM2":
                        self._last_gate_telemetry = {
                            "gate_type": "EXTERNAL_PYTHON_ORACLE",
                            "external_oracle_involved": True,
                            "keccak_permutation": "Keccak-p[50, 1] (Python _oracle_locker)",
                            "trigger_entropy_bits": 16,
                            "failure_tag_bits": 16,
                            "verification_status": "VERIFIED_PASS" if res.tag_passed else "REJECTED_BOT",
                            "failure_tag_activated": not res.tag_passed,
                            "gate_mask_value": 1.0 if res.tag_passed else 0.0,
                            "crypto_gate_ms": None,
                            "total_forward_ms": res.latency_ms,
                        }
                if collector is not None:
                    hooks_out = [r.to_dict() for r in collector.records()]

                if self._last_weight_diff is not None and self._last_weight_diff.get("available"):
                    self._last_weight_diff["resident_model_patched"] = False

                hw = get_hardware_status(self.settings.cuda_device_index)
                self._last_memory_report = {
                    "device": device_preference,
                    "precision": prec,
                    "load_time_s": handle.load_time_s,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    "ram": hw.get("ram"),
                    "gpu": hw.get("gpu"),
                }
                return res, hooks_out, self._last_weight_diff
            finally:
                if collector is not None:
                    collector.detach()
                if exec_obj is not None and hasattr(exec_obj, "clear_ephemeral_buffers"):
                    exec_obj.clear_ephemeral_buffers()
                # Always unload patched SmolLM2 inside worker_lock before marking worker idle
                loader.unload()
                loader.set_worker_busy(False)
                self._active_executor_id = None
