"""Fixed configuration, predeclared margins, paths, and hardware telemetry for Phase 8.3."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import psutil
import torch as t

# Predefined 10 independent seeds specified in Phase 8.3 methodology
PHASE8_3_SEEDS: tuple[int, ...] = (42, 1337, 2026, 7, 21, 99, 123, 314, 777, 2025)
PHASE8_3_PRECISIONS: tuple[str, ...] = ("bf16", "fp32")

ROOT_DIR = Path(__file__).resolve().parents[2]
PHASE8_3_RESULTS_DIR = ROOT_DIR / "experiments" / "results" / "phase8_3"

SUBDIRS = {
    "reproducibility": PHASE8_3_RESULTS_DIR / "reproducibility",
    "prompt_stability": PHASE8_3_RESULTS_DIR / "prompt_stability",
    "f4a_wrong_carrier": PHASE8_3_RESULTS_DIR / "f4a_wrong_carrier",
    "f4b_wikitext2_nll": PHASE8_3_RESULTS_DIR / "f4b_wikitext2_nll",
    "manifests": PHASE8_3_RESULTS_DIR / "manifests",
    "analysis": PHASE8_3_RESULTS_DIR / "analysis",
}

# Predeclared statistical parameters (locked prior to experimental runs)
ALPHA = 0.05
F4A_CHANCE_BOUNDS: tuple[float, float] = (0.45, 0.55)
F4A_PAIRED_BOUNDS: tuple[float, float] = (-0.05, 0.05)
F4A_NUM_ORTHOGONAL_CARRIERS = 16

F4B_NLL_BOUNDS: tuple[float, float] = (-0.02, 0.02)
F4B_STRICT_NLL_BOUNDS: tuple[float, float] = (-0.005, 0.005)
F4B_CONTEXT_LENGTH = 1024
F4B_BOOTSTRAP_RESAMPLES = 10000
F4B_BOOTSTRAP_BLOCK_LEN = 5

USPTO_NPZ_PATH = ROOT_DIR / "datasets" / "uspto" / "reconstructed" / "uspto_64bit_morgan_balanced.npz"
WIKITEXT2_CACHE_DIR = ROOT_DIR / "datasets" / "wikitext2"
PHASE7_HOST_ARTIFACTS_DIR = ROOT_DIR / "models" / "phase7_host_artifacts"


def ensure_phase8_3_dirs() -> dict[str, Path]:
    """Create organized Phase 8.3 output directories without mutating historical artifacts."""
    for p in SUBDIRS.values():
        p.mkdir(parents=True, exist_ok=True)
    return dict(SUBDIRS)


def capture_resource_telemetry(device_index: int = 0) -> dict[str, Any]:
    """Capture honest CPU RAM, PyTorch CUDA allocation, and nvidia-smi utilization/temp if available."""
    vm = psutil.virtual_memory()
    rss = psutil.Process().memory_info().rss
    snap: dict[str, Any] = {
        "ram_total_mib": round(vm.total / (1024**2), 2),
        "ram_available_mib": round(vm.available / (1024**2), 2),
        "process_rss_mib": round(rss / (1024**2), 2),
        "cuda_available": t.cuda.is_available(),
    }
    if t.cuda.is_available():
        snap["torch_vram_allocated_mib"] = round(t.cuda.memory_allocated(device_index) / (1024**2), 2)
        snap["torch_vram_reserved_mib"] = round(t.cuda.memory_reserved(device_index) / (1024**2), 2)
        snap["torch_vram_max_allocated_mib"] = round(t.cuda.max_memory_allocated(device_index) / (1024**2), 2)

    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            out = subprocess.check_output(
                [
                    smi,
                    f"--id={device_index}",
                    "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3,
            ).strip()
            parts = [x.strip() for x in out.split(",")]
            if len(parts) == 4:
                snap["nvidia_smi"] = {
                    "gpu_util_pct": float(parts[0]),
                    "gpu_temp_c": float(parts[1]),
                    "vram_used_mib": float(parts[2]),
                    "vram_total_mib": float(parts[3]),
                }
        except Exception:
            pass
    return snap
