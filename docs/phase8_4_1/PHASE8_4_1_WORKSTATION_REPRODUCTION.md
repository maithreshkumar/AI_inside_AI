# Phase 8.4.1 Independent RTX 4050 Workstation Reproduction

**Reproduction Runner:** `.\.venv\Scripts\python.exe -m research.phase8_4_1.reproduce_workstation` (`COMPLETED`, `44.69 s` wall time, `reproduction_passed = true`)  
**Manifest & Raw Outputs:** [workstation_reproduction/manifest.json](../../experiments/results/phase8_4_1/workstation_reproduction/manifest.json), [raw_observations.json](../../experiments/results/phase8_4_1/workstation_reproduction/raw_observations.json), [derived_metrics.json](../../experiments/results/phase8_4_1/workstation_reproduction/derived_metrics.json)  
**Environment:** Windows 11 (`Windows-11-10.0.26300-SP0`), `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140.5 MiB` total VRAM, `4346.0 MiB` free at start), `16107.9 MiB` RAM (`2724.0 MiB` available at start), Python `3.13.14`, `torch==2.9.1+cu128`, CUDA `12.8`, cuDNN `91002`.

---

## 1. Independent Measurement vs. Original Phase 8.4 Metrics

| Metric (`HOST_CRYPTO_GATED_SMOLLM2`, `seed=42`) | Original Phase 8.4 (`BF16` / `FP32`) | Audit Reproduction (`BF16` / `FP32`) | Parity Assessment |
|---|---|---|---|
| SmolLM2 Load Latency (`s`) | `1.999` / `0.842` | `3.215` / `0.753` | Reproduces (`~0.75–3.2s` warm/disk cache) |
| Encrypted Bundle Init (`ms`) | `28.166` / `11.484` | `1.998` / `4.471` | Reproduces (`< 30 ms`) |
| Valid `subset_parity` Accuracy (`N=16`) | `1.0000` / `1.0000` | **`1.0000` / `1.0000`** | **Exact match** |
| Valid `morgan_chemistry` Accuracy (`N=2,000`) | `0.8580` / `0.8530` | **`0.8580` / `0.8530`** | **Exact match** |
| Single-Request Crypto Gate (`10x` mean ± std `ms`) | `131.826` / `139.080` *(chem)* | **`88.488 ± 25.565` / `107.216 ± 37.124`** | Consistent (`~88–139 ms` CUDA jitter) |
| End-to-End Parity Request (`10x` mean ± std `ms`) | `313.17 ± 227.01` / `248.46 ± 70.76` | **`155.955 ± 108.534` / `146.061 ± 37.431`** | First-call CUDA JIT warmup explains variance |
| End-to-End `N=2,000` Chem Forward (`ms`) | `1225.377` / `1572.303` | `773.004` / `1496.746` | Reproduces cleanly |
| Wrong 1-Bit-Flipped Key `tag_valid` / `max \|p - 0.5\|` | `False` (`0.0`) / `False` (`0.0`) | **`False` (`0.0`) / `False` (`0.0`)** | **Exact match** |
| Peak PyTorch VRAM (`MiB`) | `880.25` / `1423.27` | **`728.21` / `1423.75`** | Well under `6140.5 MiB` budget |
| `nvidia-smi` Total VRAM / GPU Util% / Temp | `1118 MiB` (`15%`, `50.7°C`) / `1650 MiB` (`11%`, `54.0°C`) | `1008 MiB` (`23%`, `61.1°C`) / `1696 MiB` (`30%`, `61.2°C`) | Consistent under active desktop GPU |
| Process RSS (`MiB`) / Unload Time (`s`) | `2359.09` (`0.251`) / `2747.70` (`0.211`) | `1581.46` (`0.193`) / `1638.79` (`0.208`) | Clean memory headroom (`< 16 GB`) |
| `pass1` + `Qwen2.5-3B-Instruct` (`NF4`) Restore (`s`) | `14.114 s` | **`11.954 s`** (`restored: Qwen/Qwen2.5-3B-Instruct`) | Verified single-slot recovery |
| Concurrent `pass1` + `Qwen` Chat (`asyncio.gather`) | `13.959 s` (`ok / ok`) | **`11.285 s` (`ok / ok`)** | Verified serialized execution |
| Mismatched DPAPI Key (`pass1`) | `tag_passed=false`, `output=null`, `normal_model_a` | **`tag_passed=false`, `output=null`, `normal_model_a`** | Exact fail-closed reproduction |

---

## 2. Classification of Discrepancies

- **No accuracy or security discrepancy:** Exact accuracy (`1.0` parity, `0.858` BF16 / `0.853` FP32 chem) and `0.0` wrong-key deviation reproduced bit-for-bit.
- **Latency & RSS variation:** First-run CUDA lazy allocation accounts for the initial high standard deviation (`155.955 ± 108.534 ms` vs `313.17 ± 227.01 ms`), while lower baseline RSS (`~1.6 GiB` vs `~2.4 GiB`) reflects running `reproduce_workstation.py` without running multi-pass pre-validation allocations in the same Python process.
