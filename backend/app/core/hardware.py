"""Read-only hardware, Python, PyTorch, RAM, and CUDA environment diagnostics."""

import os
import platform
import sys
from typing import Any

import psutil
import torch


def get_hardware_status(device_index: int = 0) -> dict[str, Any]:
    """Inspect Python, PyTorch, system RAM, CUDA availability, and GPU VRAM without loading models."""
    cuda_available = torch.cuda.is_available()
    gpu_info: dict[str, Any] | None = None

    if cuda_available and device_index < torch.cuda.device_count():
        props = torch.cuda.get_device_properties(device_index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        gpu_info = {
            "index": device_index,
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "multi_processor_count": props.multi_processor_count,
            "total_vram_mib": round(total_bytes / (1024 * 1024), 1),
            "free_vram_mib": round(free_bytes / (1024 * 1024), 1),
            "torch_allocated_mib": round(torch.cuda.memory_allocated(device_index) / (1024 * 1024), 2),
            "torch_reserved_mib": round(torch.cuda.memory_reserved(device_index) / (1024 * 1024), 2),
        }

    vm = psutil.virtual_memory()
    proc_rss_mib = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if cuda_available else None,
        "gpu_count": torch.cuda.device_count() if cuda_available else 0,
        "gpu": gpu_info,
        "ram": {
            "total_ram_mib": round(vm.total / (1024 * 1024), 1),
            "available_ram_mib": round(vm.available / (1024 * 1024), 1),
            "used_ram_mib": round(vm.used / (1024 * 1024), 1),
            "process_rss_mib": proc_rss_mib,
        },
    }
