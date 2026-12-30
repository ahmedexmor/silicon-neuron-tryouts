<div align="center">

```text
   SPIKE TRAIN  //  V = V - (V >> leak_shift)
   ─────────────────────────────────────────────────────────────
    __      __         _     __        ___        __      _
   |  |    |  |   _   | |   |  |      |   |      |  |    | |
___|  |____|  |__| |__| |___|  |______|   |______|  |____| |____
     0.84 us        NEON / AVX2       INT8->INT16      128.7K/s
```

# silicon-neuron

**Spiking neurons on bare metal — no interpreter, no GC, no waiting around.**

[![License](https://img.shields.io/badge/License-Apache_2.0-7D6127.svg?style=flat-square)](LICENSE)
[![Standard](https://img.shields.io/badge/C%2B%2B-17-1C1915.svg?style=flat-square)](#quickstart)
[![SIMD](https://img.shields.io/badge/SIMD-NEON_%7C_AVX2-2C4A6E.svg?style=flat-square)](#under-the-hood)
[![Latency](https://img.shields.io/badge/FashionMNIST-0.84_%C2%B5s-9B2C20.svg?style=flat-square)](#parity--benchmark-notes)

</div>

---

Most neural nets ask for a GPU, a runtime, and three gigabytes of patience. **silicon-neuron** asks for a C++17 compiler and gets out of the way.

It is a native sparse spiking accumulator and quantized LIF inference library with flat C bindings for Python (`ctypes`). When less than `15%` of neurons fire, it skips the matrix multiply entirely and runs inlined **ARM NEON / x86 AVX2** row accumulation straight into membrane potentials. When spikes get crowded, it hands off to Apple Accelerate `cblas_sgemv` — unless you pass `disable_blas = true` so eight worker threads stop elbowing each other over shared BLAS/AMX silicon.

## Quickstart

Requires a C++17 compiler (`clang++` on macOS, `g++` on Linux) and `make`. No external datasets required.

```bash
# 1. Build native shared library + CLI binaries
#    macOS: libneuron_unified.dylib (-mcpu=native, -framework Accelerate)
#    Linux: libneuron_unified.so (-march=native -pthread)
make all

# 2. Run standalone synthetic latency benchmark
./benchmark_native --synthetic --iters 50000

# 3. Run multi-threaded parity & scaling check (1T vs NT bit-exact)
./validate_native --synthetic --samples 512 --passes 20

# 4. Run Python/ctypes parity tests against PyTorch
python3 -m unittest discover -s tests -v
# or
pytest tests/test_synthetic_parity.py -v

# Clean build artifacts
make clean
```

## Under the Hood

`SpikingNetwork` exposes two engines and a tiny hardware bag of tricks behind `include/spiking_network_unified.h`:

1. **Float32 Hybrid Engine (`use_quantized = false`)** — Switches per layer on a `15%` active-spike density threshold:
   - **Sparse (`< 15%` active):** inlined ARM NEON / AVX2 row-wise vector accumulation directly into membrane potentials.
   - **Dense (`>= 15%` active, `!disable_blas`):** `cblas_sgemv` via Apple Accelerate on macOS; portable scalar loop on Linux.
   - **`disable_blas = true`:** bypasses shared BLAS/AMX resources for contention-free multi-threaded execution.
2. **Quantized INT8/INT16 LIF Engine (`use_quantized = true`)** — `int8_t` synaptic weights and `int16_t` membrane potentials with soft reset and shift-based leak decay: `V = V - (V >> leak_shift)`. Uses widening vector accumulation (`vmovl_s8` + `vaddq_s16` on NEON; `_mm256_cvtepi8_epi16` + `_mm256_add_epi16` on AVX2) with software prefetching on dense paths and saturating arithmetic (`vqaddq_s16` / `_mm256_adds_epi16` / clamped fallback) to avoid silent wraparound. Also ships `simd_dot_product_int8` (`vdotq_s32` when `__ARM_FEATURE_DOTPROD` is available; portable NEON/scalar fallback otherwise).
3. **Built-in Retinal Edge Filter (`forward_raw`)** — Self-contained `3x3` Sobel edge-magnitude filter with replicate boundary padding, converting raw grayscale images straight into active spike indices inside C++ (requires square `input_size_`, `w * w == input_size_`).
4. **Zero-Copy Weight Sharing (`share_weights_from`)** — Worker threads own only lightweight activation buffers while sharing read-only weight arrays from a master instance (validating quantization mode and layer dimensions before sharing).

> **Build note:** The default `Makefile` enables `-ffast-math`, assuming finite floating-point inputs (`NaN`/`Inf` semantics are not preserved). Override `ARCH_FLAGS` as needed.

## CLI Reference

- **`benchmark_native`** — `--synthetic` (in-memory deterministic weights), `--data-dir <path>` (binary weights), `--iters <N>` (default: `100000`).
- **`validate_native`** — `--synthetic` (1T vs multi-thread bit-exact parity), `--data-dir <path>`, `--dataset <path>` (`cifar100_val.bin` format), `--samples <N>` (default: `512`), `--passes <N>` (default: `20` synthetic, `100` dataset).

Optional dataset helpers in `tests/` (see [`data/README.md`](data/README.md)):
- `tests/export_cifar100.py --data-dir <dir> --out-dir <dir>`
- `tests/validate_unified.py --lib <path> --data-dir <weights_dir> --dataset-dir <dir>` (also supports `--synthetic`)
- `tests/benchmark_sparsity_unified.py --lib <path> --data-dir <weights_dir> --dataset-dir <dir>`

<details>
<summary>Parity &amp; Benchmark Notes</summary>

All recorded measurements below were collected on **Apple M3 Mac Pro** (macOS, Apple Clang `17.0.0`, single-threaded PyTorch CPU baseline). Linux native measurements are **not measured**.

### Single-Image Latency (Batch Size = 1, Apple M3 Mac Pro)

| Workload / Config | Active Density | Float32 C++ | Quantized C++ (INT8/INT16) | PyTorch CPU (1T) |
|---|---:|---:|---:|---:|
| FashionMNIST (`784 -> 256 -> 10`) | 14.4% | 1.09 us | 0.84 us | 24.11 us |
| FashionMNIST (`784 -> 256 -> 10`) | 44.0% | N/A | 3.66 us | N/A |
| CIFAR-10 (`1024 -> 512 -> 10`) | 66.1% | 10.04 us | 18.28 us | 30.02 us |
| CIFAR-100 (`1024 -> 1024 -> 100`, pre-extracted spikes) | N/A | 21.49 us | 32.77 us | 42.18 us |
| CIFAR-100 (`1024 -> 1024 -> 100`, with C++ Sobel retina) | N/A | 24.37 us | 42.30 us | 62.27 us |
| Linux (x86_64 / aarch64) | N/A | not measured | not measured | not measured |

### Parity &amp; Accuracy (10,000 validation images, Apple M3 Mac Pro)

| Dataset | Float32 Accuracy | Quantized Accuracy | Parity Match vs Reference |
|---|---:|---:|---:|
| FashionMNIST | 82.39% | 82.38% | 100.00% |
| CIFAR-10 | 26.13% | 25.84% | 100.00% |
| CIFAR-100 | 7.09% | 7.14% | 100.00% |

### Multi-Threaded Scaling (CIFAR-100, 1,000,000 inferences, 8 Threads, Apple M3 Mac Pro)

With `disable_blas = true` on multi-threaded Float32, dynamic atomic scheduling (`std::atomic<int>`), and shared read-only weights (`share_weights_from`):

| Engine (8 Threads) | Throughput (img/sec) | Speedup vs 1T | Parallel Efficiency |
|---|---:|---:|---:|
| Quantized INT8/INT16 | 128,672.7 | 5.30x | 66.3% |
| Float32 (local vector cores, BLAS disabled) | 77,202.6 | 2.31x | N/A |
| Linux (x86_64 / aarch64) | not measured | not measured | not measured |

</details>

## Citation

```bibtex
@software{elbadaoui2026siliconneuron,
  author       = {El Badaoui, Ahmed},
  title        = {silicon-neuron: Native C++ SIMD Sparse Spiking Accumulator Library},
  year         = {2026},
  license      = {Apache-2.0},
  url          = {https://github.com/ahmedexmor/silicon-neuron-tryouts},
  affiliation  = {LAVETE Lab, FST Settat, Universit{\'e} Hassan 1er}
}
```

See [`CITATION.cff`](CITATION.cff) for CFF 1.2.0 metadata.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
