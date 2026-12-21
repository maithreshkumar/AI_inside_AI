# Phase 0 Environment & Compatibility Decisions

## Verified Host Environment (2026-11-27)

- **Python Selected:** `Python 3.13.14` (64-bit, `MSC v.1944`) inside isolated `E:\AI inside AI\.venv`.
  - Global `Python 3.14.3` on PATH currently has `torch 2.12.0+cpu` (`cuda: False`) and was left untouched.
- **GPU & Driver:** NVIDIA GeForce RTX 4050 Laptop GPU (`6141 MiB` total VRAM, `~5642 MiB` free at idle), NVIDIA Driver `621.24` (CUDA UMD `13.5`).
- **PyTorch Wheel Selection:** `torch==2.9.1+cu128` (`cp313-cp313-win_amd64.whl`).
  - Verified directly from `https://download.pytorch.org/whl/cu128/torch/` for Python 3.13 on Windows.
  - Matches `arXiv:2610.13928v2`'s PyTorch `2.9` baseline while remaining compatible with `bitsandbytes>=0.50.2`, `transformers>=5.24`, and `reifier==0.0.3` (note: `reifier`'s optional `[cu128]` extra metadata pins `torch<2.9`, though core `reifier` only requires `numpy>=1.26.0` and its paper used PyTorch 2.9; this will be checked explicitly before Phase 1 install).
- **DPAPI Verification:** `ctypes.windll.crypt32.CryptProtectData` and `CryptUnprotectData` verified available on Windows 11 + Python 3.13.
- **Frontend Stack:** Node.js `v26.7.0`, `react@19.3.1`, `vite@8.4.0`, `react-router-dom@7.18.7`, `typescript`.
